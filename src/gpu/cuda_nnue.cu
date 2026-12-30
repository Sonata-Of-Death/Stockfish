/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "cuda_nnue.h"

#include "../nnue/features/full_threats.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace Stockfish::GPU {

namespace {

constexpr int MLP_WARPS_PER_BLOCK    = 8;
constexpr int BLOCK_THREADS          = 128;
constexpr int PERSISTENT_GRID_BLOCKS = CUDA_STREAM_POOL_SIZE;
constexpr int PERSISTENT_SLICE_MS    = 120;
constexpr int PIPELINE_STAGES        = 2;
constexpr int PIPELINE_MIN_COUNT     = 1024;
constexpr int WMMA_MIN_BATCH         = 256;
constexpr int WMMA_TILE              = 16;

constexpr uint32_t COMPACT_THREAT_DIMS = 59808u;
constexpr uint32_t COMPACT_PP_BASE     = 59808u;
constexpr int32_t  COMPACT_SCALE_MIN   = -31506;
constexpr int32_t  COMPACT_SCALE_MAX   = 31506;

static_assert(PIECE_NB == 16, "Compact kernel expects PIECE_NB == 16");
static_assert(PIECE_TYPE_NB == 8, "Compact kernel expects PIECE_TYPE_NB == 8");
static_assert(SQUARE_NB == 64, "Compact kernel expects SQUARE_NB == 64");

__constant__ uint64_t c_pawnPairBB[64];
__constant__ uint64_t c_knightAttacks[64];
__constant__ uint64_t c_diagMasks[64];
__constant__ uint64_t c_antidiagMasks[64];

struct DeviceCompactLuts {
    const uint32_t* threatLut1;
    const uint16_t* threatLut2;
};

struct DeviceNetworkView {
    const int16_t* ftBiases;
    const int8_t*  psqWeights;
    const int8_t*  threatAndPpWeights;
    const int32_t* fc0Biases;
    const int32_t* fc0WeightsPacked;
    const int8_t*  fc0WeightsWmma;
    const int32_t* fc1Biases;
    const int32_t* fc1WeightsPacked;
    const int32_t* fc2Biases;
    const int32_t* fc2WeightsPacked;
    uint32_t       storedLayerStacks;
};

bool check_cuda(cudaError_t err, const char* context, std::string& errorOut) {
    if (err == cudaSuccess)
        return true;
    errorOut = std::string(context) + ": " + cudaGetErrorString(err);
    (void)cudaGetLastError();
    return false;
}

template<typename T>
void free_device(T*& ptr) {
    if (ptr != nullptr)
    {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template<typename T>
void free_host_pinned(T*& ptr) {
    if (ptr != nullptr)
    {
        cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

template<typename T>
bool alloc_device(T*& ptr, std::size_t count, const char* label, std::string& errorOut) {
    free_device(ptr);
    if (count == 0)
        return true;
    return check_cuda(cudaMalloc(&ptr, count * sizeof(T)), label, errorOut);
}

std::vector<int32_t> pack_layer_weights(const int8_t* const* srcStacks,
                                        uint32_t             numStacks,
                                        int                  inDims,
                                        int                  outDims) {
    const int            kChunks = inDims / 4;
    std::vector<int32_t> packed(std::size_t(numStacks) * kChunks * outDims);
    for (uint32_t b = 0; b < numStacks; ++b)
    {
        const int8_t* src = srcStacks[b];
        for (int k = 0; k < kChunks; ++k)
        {
            for (int o = 0; o < outDims; ++o)
            {
                const int8_t* w = &src[o * inDims + k * 4];
                const uint32_t u = static_cast<uint8_t>(w[0])
                                 | (static_cast<uint32_t>(static_cast<uint8_t>(w[1])) << 8)
                                 | (static_cast<uint32_t>(static_cast<uint8_t>(w[2])) << 16)
                                 | (static_cast<uint32_t>(static_cast<uint8_t>(w[3])) << 24);
                packed[(std::size_t(b) * kChunks + k) * outDims + o] = static_cast<int32_t>(u);
            }
        }
    }
    return packed;
}

std::vector<int32_t> gather_layer_biases(const int32_t* const* srcStacks,
                                         uint32_t              numStacks,
                                         int                   outDims) {
    std::vector<int32_t> out(std::size_t(numStacks) * outDims);
    for (uint32_t b = 0; b < numStacks; ++b)
        std::memcpy(&out[std::size_t(b) * outDims], srcStacks[b], outDims * sizeof(int32_t));
    return out;
}

__device__ __forceinline__ int32_t eval_mlp_epilogue(const DeviceNetworkView& net,
                                                     int32_t                  fc0Acc,
                                                     int32_t                  bucket,
                                                     int                      lane) {
    const int64_t  fc0_64  = static_cast<int64_t>(fc0Acc);
    const int64_t  sqr0_64 = (fc0_64 * fc0_64) >> 21;
    const uint32_t sqr0    = static_cast<uint32_t>(sqr0_64 > 127 ? 127 : sqr0_64);
    const int32_t  c0      = fc0Acc >> 7;
    const uint32_t clip0   = static_cast<uint32_t>(c0 < 0 ? 0 : (c0 > 127 ? 127 : c0));

    const int      base4        = lane & ~3;
    const uint32_t fc0SqrPacked = __shfl_sync(0xFFFFFFFFu, sqr0, base4 + 0)
                                | (__shfl_sync(0xFFFFFFFFu, sqr0, base4 + 1) << 8)
                                | (__shfl_sync(0xFFFFFFFFu, sqr0, base4 + 2) << 16)
                                | (__shfl_sync(0xFFFFFFFFu, sqr0, base4 + 3) << 24);
    const uint32_t fc0ClipPacked = __shfl_sync(0xFFFFFFFFu, clip0, base4 + 0)
                                 | (__shfl_sync(0xFFFFFFFFu, clip0, base4 + 1) << 8)
                                 | (__shfl_sync(0xFFFFFFFFu, clip0, base4 + 2) << 16)
                                 | (__shfl_sync(0xFFFFFFFFu, clip0, base4 + 3) << 24);

    int32_t        fc1Acc = net.fc1Biases[bucket * L3 + lane];
    const int32_t* fc1W   = net.fc1WeightsPacked + bucket * (((L2 * 2) / 4) * L3);

#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int32_t in4 = static_cast<int32_t>(__shfl_sync(0xFFFFFFFFu, fc0SqrPacked, j * 4));
        fc1Acc            = __dp4a(fc1W[j * L3 + lane], in4, fc1Acc);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int32_t in4 = static_cast<int32_t>(__shfl_sync(0xFFFFFFFFu, fc0ClipPacked, j * 4));
        fc1Acc            = __dp4a(fc1W[(8 + j) * L3 + lane], in4, fc1Acc);
    }

    const int64_t  fc1_64  = static_cast<int64_t>(fc1Acc);
    const int64_t  sqr1_64 = (fc1_64 * fc1_64) >> 19;
    const uint32_t sqr1    = static_cast<uint32_t>(sqr1_64 > 127 ? 127 : sqr1_64);
    const int32_t  c1      = fc1Acc >> 6;
    const uint32_t clip1   = static_cast<uint32_t>(c1 < 0 ? 0 : (c1 > 127 ? 127 : c1));

    const uint32_t fc1SqrPacked = __shfl_sync(0xFFFFFFFFu, sqr1, base4 + 0)
                                | (__shfl_sync(0xFFFFFFFFu, sqr1, base4 + 1) << 8)
                                | (__shfl_sync(0xFFFFFFFFu, sqr1, base4 + 2) << 16)
                                | (__shfl_sync(0xFFFFFFFFu, sqr1, base4 + 3) << 24);
    const uint32_t fc1ClipPacked = __shfl_sync(0xFFFFFFFFu, clip1, base4 + 0)
                                 | (__shfl_sync(0xFFFFFFFFu, clip1, base4 + 1) << 8)
                                 | (__shfl_sync(0xFFFFFFFFu, clip1, base4 + 2) << 16)
                                 | (__shfl_sync(0xFFFFFFFFu, clip1, base4 + 3) << 24);

    const int      chunkSrcLane = (lane & 7) * 4;
    const uint32_t cFc0Sqr      = __shfl_sync(0xFFFFFFFFu, fc0SqrPacked, chunkSrcLane);
    const uint32_t cFc0Clip     = __shfl_sync(0xFFFFFFFFu, fc0ClipPacked, chunkSrcLane);
    const uint32_t cFc1Sqr      = __shfl_sync(0xFFFFFFFFu, fc1SqrPacked, chunkSrcLane);
    const uint32_t cFc1Clip     = __shfl_sync(0xFFFFFFFFu, fc1ClipPacked, chunkSrcLane);

    const uint32_t fc2In4 = (lane < 8)  ? cFc0Sqr
                          : (lane < 16) ? cFc0Clip
                          : (lane < 24) ? cFc1Sqr
                                        : cFc1Clip;

    int32_t fc2Partial =
      __dp4a(net.fc2WeightsPacked[bucket * 32 + lane], static_cast<int32_t>(fc2In4), 0);

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        fc2Partial += __shfl_down_sync(0xFFFFFFFFu, fc2Partial, offset);

    const int32_t fc0_30 = __shfl_sync(0xFFFFFFFFu, fc0Acc, 30);
    const int32_t fc0_31 = __shfl_sync(0xFFFFFFFFu, fc0Acc, 31);

    if (lane == 0)
    {
        const int32_t     fwdOut = net.fc2Biases[bucket] + fc2Partial + (fc0_30 - fc0_31);
        constexpr int64_t denom  = 128LL * 64LL * 2LL;
        return static_cast<int32_t>((static_cast<int64_t>(fwdOut) * 600LL) / denom);
    }
    return 0;
}

__device__ __forceinline__ int32_t eval_mlp_warp(const DeviceNetworkView& net,
                                                 const uint8_t*           transformed,
                                                 int32_t                  bucket,
                                                 int                      lane) {
    const int32_t* in32 = reinterpret_cast<const int32_t*>(transformed);

    int32_t        fc0Acc = net.fc0Biases[bucket * L2 + lane];
    const int32_t* fc0W   = net.fc0WeightsPacked + bucket * ((L1 / 4) * L2);

    for (int base = 0; base < L1 / 4; base += 32)
    {
        const int32_t myIn4 = in32[base + lane];
#pragma unroll
        for (int j = 0; j < 32; ++j)
        {
            const int32_t in4 = __shfl_sync(0xFFFFFFFFu, myIn4, j);
            if (in4 != 0)
                fc0Acc = __dp4a(fc0W[(base + j) * L2 + lane], in4, fc0Acc);
        }
    }

    return eval_mlp_epilogue(net, fc0Acc, bucket, lane);
}

template<int Sign>
__device__ __forceinline__ void apply_weight_row8(int16_t acc[8], const int8_t* rowPtr) {
    const int2    packed = *reinterpret_cast<const int2*>(rowPtr);
    const int8_t* bytes  = reinterpret_cast<const int8_t*>(&packed);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        acc[k] = static_cast<int16_t>(acc[k] + Sign * static_cast<int32_t>(bytes[k]));
}

__device__ __forceinline__ void pairwise_transform_128(const int16_t s_acc[2][L1],
                                                       uint32_t      s_transformed32[L1 / 4],
                                                       int           p0Persp,
                                                       int           p1Persp,
                                                       int           tid) {
    const int persp[2] = {p0Persp, p1Persp};
    for (int p = 0; p < 2; ++p)
    {
        const int16_t* row    = s_acc[persp[p]];
        const int      jBase  = tid * 4;
        uint32_t       packed = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            int32_t s0 = row[jBase + k];
            int32_t s1 = row[jBase + k + (L1 / 2)];
            s0         = s0 < 0 ? 0 : (s0 > 255 ? 255 : s0);
            s1         = s1 < 0 ? 0 : (s1 > 255 ? 255 : s1);
            const uint32_t val = (static_cast<uint32_t>(s0) * static_cast<uint32_t>(s1)) >> 9;
            packed |= (val << (k * 8));
        }
        s_transformed32[p * 128 + tid] = packed;
    }
}

__device__ __forceinline__ int32_t eval_full_block(const DeviceNetworkView& net,
                                                   const GpuFullRequest&    req,
                                                   int                      tid,
                                                   int16_t                  s_acc[2][L1],
                                                   uint32_t                 s_transformed32[L1 / 4]) {
    const int elemBase = tid * 8;
    for (int p = 0; p < 2; ++p)
    {
        int16_t acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = net.ftBiases[elemBase + k];

        const int nPsq = static_cast<int>(req.psqCount[p]);
        for (int i = 0; i < nPsq; ++i)
        {
            const std::size_t feat = req.psqFeatures[p][i];
            apply_weight_row8<+1>(acc, net.psqWeights + feat * L1 + elemBase);
        }

        const int nThr = static_cast<int>(req.threatCount[p]);
        for (int i = 0; i < nThr; ++i)
        {
            const std::size_t feat = req.threatFeatures[p][i];
            apply_weight_row8<+1>(acc, net.threatAndPpWeights + feat * L1 + elemBase);
        }

#pragma unroll
        for (int k = 0; k < 8; ++k)
            s_acc[p][elemBase + k] = acc[k];
    }

    __syncthreads();
    pairwise_transform_128(s_acc, s_transformed32, 0, 1, tid);
    __syncthreads();

    if (tid < 32)
        return eval_mlp_warp(net, reinterpret_cast<const uint8_t*>(s_transformed32), req.bucket, tid);
    return 0;
}

__global__ void nnue_mlp_warp_kernel(DeviceNetworkView    net,
                                     const GpuMlpRequest* requests,
                                     int                  count,
                                     int32_t*             outValues) {
    const int warpId = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int posIdx = blockIdx.x * MLP_WARPS_PER_BLOCK + warpId;
    if (posIdx >= count)
        return;

    const GpuMlpRequest& req = requests[posIdx];
    const int32_t        val = eval_mlp_warp(net, req.transformed, req.bucket, lane);
    if (lane == 0)
        outValues[posIdx] = val;
}

// Each block handles exactly WMMA_TILE (16) requests sharing the same layer-stack bucket.
__global__ void nnue_mlp_wmma_kernel(DeviceNetworkView    net,
                                     const GpuMlpRequest* tileRequests,
                                     int                  tileCount,
                                     int32_t*             outValues) {
    const int tileIdx = blockIdx.x;
    if (tileIdx >= tileCount)
        return;

    const int            basePos = tileIdx * WMMA_TILE;
    const int32_t        bucket  = tileRequests[basePos].bucket;
    const int            warpId  = threadIdx.x >> 5;
    const int            lane    = threadIdx.x & 31;
    __shared__ int32_t   s_fc0[WMMA_TILE][L2];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda::wmma;
    __shared__ signed char s_a[WMMA_TILE][32];
    const signed char*     wBase =
      reinterpret_cast<const signed char*>(net.fc0WeightsWmma)
      + std::size_t(bucket) * L2 * L1 + std::size_t(warpId) * WMMA_TILE * L1;

    fragment<accumulator, 16, 16, 16, int32_t> accFrag;
    fill_fragment(accFrag, 0);

    for (int kBase = 0; kBase < L1; kBase += 32)
    {
        const int tid = threadIdx.x;
        // 64 threads load 16x32 bytes (512 bytes) = 8 bytes per thread (two int32s)
        const int row = tid >> 2;         // 0..15
        const int col = (tid & 3) * 8;    // 0, 8, 16, 24
        const int2 v  = *reinterpret_cast<const int2*>(&tileRequests[basePos + row].transformed[kBase + col]);
        *reinterpret_cast<int2*>(&s_a[row][col]) = v;
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 32; ks += 16)
        {
            fragment<matrix_a, 16, 16, 16, signed char, row_major> aFrag;
            fragment<matrix_b, 16, 16, 16, signed char, col_major> bFrag;
            load_matrix_sync(aFrag, &s_a[0][ks], 32);
            load_matrix_sync(bFrag, wBase + kBase + ks, L1);
            mma_sync(accFrag, aFrag, bFrag, accFrag);
        }
        __syncthreads();
    }

    store_matrix_sync(&s_fc0[0][warpId * WMMA_TILE], accFrag, L2, mem_row_major);
    __syncthreads();

    const int32_t fc0Bias = net.fc0Biases[bucket * L2 + lane];
    for (int m = warpId; m < WMMA_TILE; m += 2)
    {
        const int32_t fc0Acc = s_fc0[m][lane] + fc0Bias;
        const int32_t val    = eval_mlp_epilogue(net, fc0Acc, bucket, lane);
        if (lane == 0)
            outValues[basePos + m] = val;
    }
#else
    (void)s_fc0;
    for (int m = warpId; m < WMMA_TILE; m += 2)
    {
        const int32_t val =
          eval_mlp_warp(net, tileRequests[basePos + m].transformed, bucket, lane);
        if (lane == 0)
            outValues[basePos + m] = val;
    }
#endif
}

__global__ void nnue_full_eval_kernel(DeviceNetworkView     net,
                                      const GpuFullRequest* requests,
                                      int                   count,
                                      int32_t*              outValues) {
    const int posIdx = blockIdx.x;
    if (posIdx >= count)
        return;

    __shared__ int16_t  s_acc[2][L1];
    __shared__ uint32_t s_transformed32[L1 / 4];

    const int32_t val =
      eval_full_block(net, requests[posIdx], threadIdx.x, s_acc, s_transformed32);
    if (threadIdx.x == 0)
        outValues[posIdx] = val;
}

__global__ void nnue_delta_batch_kernel(DeviceNetworkView    net,
                                        const int16_t*       parentAcc,
                                        const GpuDeltaChild* children,
                                        int                  count,
                                        int32_t*             outValues) {
    const int childIdx = blockIdx.x;
    if (childIdx >= count)
        return;

    __shared__ int16_t  s_acc[2][L1];
    __shared__ uint32_t s_transformed32[L1 / 4];

    const int            tid      = threadIdx.x;
    const int            elemBase = tid * 8;
    const GpuDeltaChild& child    = children[childIdx];

    for (int c = 0; c < 2; ++c)
    {
        int16_t        acc[8];
        const int16_t* parentRow = parentAcc + c * L1 + elemBase;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = parentRow[k];

        const int nPsqRem = static_cast<int>(child.psqRemCount[c]);
        for (int i = 0; i < nPsqRem; ++i)
            apply_weight_row8<-1>(acc, net.psqWeights + std::size_t(child.psqRem[c][i]) * L1 + elemBase);

        const int nPsqAdd = static_cast<int>(child.psqAddCount[c]);
        for (int i = 0; i < nPsqAdd; ++i)
            apply_weight_row8<+1>(acc, net.psqWeights + std::size_t(child.psqAdd[c][i]) * L1 + elemBase);

        const int nThrRem = static_cast<int>(child.threatRemCount[c]);
        for (int i = 0; i < nThrRem; ++i)
            apply_weight_row8<-1>(
              acc, net.threatAndPpWeights + std::size_t(child.threatRem[c][i]) * L1 + elemBase);

        const int nThrAdd = static_cast<int>(child.threatAddCount[c]);
        for (int i = 0; i < nThrAdd; ++i)
            apply_weight_row8<+1>(
              acc, net.threatAndPpWeights + std::size_t(child.threatAdd[c][i]) * L1 + elemBase);

#pragma unroll
        for (int k = 0; k < 8; ++k)
            s_acc[c][elemBase + k] = acc[k];
    }

    __syncthreads();
    const int stm = static_cast<int>(child.stm & 1);
    pairwise_transform_128(s_acc, s_transformed32, stm, stm ^ 1, tid);
    __syncthreads();

    if (tid < 32)
    {
        const int32_t val = eval_mlp_warp(net, reinterpret_cast<const uint8_t*>(s_transformed32),
                                          child.bucket, tid);
        if (tid == 0)
            outValues[childIdx] = val;
    }
}

__device__ __forceinline__ void copy_slot_payload_cv(uint32_t*       dst32,
                                                     const uint32_t* src32,
                                                     std::size_t     numWords,
                                                     int             tid) {
    for (std::size_t i = tid; i < numWords; i += BLOCK_THREADS)
        dst32[i] = __ldcv(src32 + i);
}

__global__ void nnue_persistent_worker_kernel(DeviceNetworkView  net,
                                              GpuPersistentSlot* slots,
                                              int                slotCount,
                                              volatile uint32_t* stopFlag,
                                              uint64_t           maxCycles) {
    __shared__ int16_t  s_acc[2][L1];
    __shared__ uint32_t s_transformed32[L1 / 4];
    __shared__ union {
        GpuMlpRequest  mlp;
        GpuFullRequest full;
    } s_req;
    __shared__ int      s_slotIdx;
    __shared__ uint32_t s_kind;
    __shared__ int      s_shouldExit;

    const int      tid        = threadIdx.x;
    const uint64_t startClock = clock64();

    while (true)
    {
        if (tid == 0)
        {
            s_slotIdx    = -1;
            s_shouldExit = 0;

            for (;;)
            {
                if (__ldcv(const_cast<const uint32_t*>(stopFlag)) != 0
                    || static_cast<uint64_t>(clock64() - startClock) >= maxCycles)
                {
                    s_shouldExit = 1;
                    break;
                }

                for (int i = 0; i < slotCount; ++i)
                {
                    const int idx = (blockIdx.x * 4 + i) % slotCount;
                    if (__ldcv(const_cast<const uint32_t*>(&slots[idx].state)) == SLOT_READY)
                    {
                        if (atomicCAS(
                              reinterpret_cast<unsigned int*>(const_cast<uint32_t*>(&slots[idx].state)),
                              SLOT_READY, SLOT_BUSY)
                            == SLOT_READY)
                        {
                            __threadfence_system();
                            s_slotIdx = idx;
                            s_kind    = __ldcv(&slots[idx].kind);
                            break;
                        }
                    }
                }

                if (s_slotIdx >= 0)
                    break;

#if __CUDA_ARCH__ >= 700
                __nanosleep(200);
#endif
            }
        }

        __syncthreads();
        if (s_shouldExit != 0)
            break;

        const int           slotIdx = s_slotIdx;
        GpuPersistentSlot&  slot    = slots[slotIdx];
        int32_t             val     = 0;

        if (s_kind == SLOT_KIND_MLP)
        {
            copy_slot_payload_cv(reinterpret_cast<uint32_t*>(&s_req.mlp),
                                 reinterpret_cast<const uint32_t*>(&slot.mlp),
                                 sizeof(GpuMlpRequest) / sizeof(uint32_t), tid);
            __syncthreads();
            if (tid < 32)
                val = eval_mlp_warp(net, s_req.mlp.transformed, s_req.mlp.bucket, tid);
        }
        else
        {
            copy_slot_payload_cv(reinterpret_cast<uint32_t*>(&s_req.full),
                                 reinterpret_cast<const uint32_t*>(&slot.full),
                                 sizeof(GpuFullRequest) / sizeof(uint32_t), tid);
            __syncthreads();
            val = eval_full_block(net, s_req.full, tid, s_acc, s_transformed32);
        }

        __syncthreads();
        if (tid == 0)
        {
            slot.result = val;
            __threadfence_system();
            slot.state = SLOT_DONE;
            __threadfence_system();
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint64_t hyperbola_line(uint64_t occupied,
                                                   uint64_t r_bb,
                                                   uint64_t r_rev,
                                                   uint64_t mask) {
    const uint64_t o   = occupied & mask;
    const uint64_t fwd = o - r_bb;
    const uint64_t rev = __brevll(__brevll(o) - r_rev);
    return (fwd ^ rev) & mask;
}

__device__ __forceinline__ uint64_t gpu_bishop_attacks(int sq, uint64_t occupied) {
    const uint64_t r_bb  = 1ULL << sq;
    const uint64_t r_rev = 1ULL << (63 - sq);
    return hyperbola_line(occupied, r_bb, r_rev, c_diagMasks[sq])
         | hyperbola_line(occupied, r_bb, r_rev, c_antidiagMasks[sq]);
}

__device__ __forceinline__ uint64_t gpu_rook_attacks(int sq, uint64_t occupied) {
    const uint64_t r_bb     = 1ULL << sq;
    const uint64_t r_rev    = 1ULL << (63 - sq);
    const uint64_t rankMask = (0xFFULL << (sq & 56)) ^ r_bb;
    const uint64_t fileMask = (0x0101010101010101ULL << (sq & 7)) ^ r_bb;
    return hyperbola_line(occupied, r_bb, r_rev, rankMask)
         | hyperbola_line(occupied, r_bb, r_rev, fileMask);
}

__device__ __forceinline__ int32_t scale_evaluation_gpu(int32_t rawNnue,
                                                        int16_t material,
                                                        uint8_t rule50) {
    int32_t v = rawNnue;
    v += static_cast<int32_t>((static_cast<int64_t>(material) * v) / 90649LL);
    v -= (v * static_cast<int32_t>(rule50)) / 189;
    if (v < COMPACT_SCALE_MIN)
        v = COMPACT_SCALE_MIN;
    else if (v > COMPACT_SCALE_MAX)
        v = COMPACT_SCALE_MAX;
    return v;
}

__global__ void nnue_compact_eval_kernel(DeviceNetworkView         net,
                                         const uint32_t*           threatLut1,
                                         const uint16_t*           threatLut2,
                                         const GpuCompactPosition* positions,
                                         int                       count,
                                         int32_t*                  outRawNnue,
                                         int32_t*                  outScaled) {
    const int posIdx = blockIdx.x;
    if (posIdx >= count)
        return;

    __shared__ GpuCompactPosition s_pos;
    __shared__ uint32_t           s_bb[9][2];
    __shared__ uint32_t           s_psqFeat[2][MAX_PSQ_ACTIVE];
    __shared__ uint16_t           s_thrFeat[2][MAX_THREAT_PP_ACTIVE];
    __shared__ int                s_psqCount[2];
    __shared__ int                s_thrCount[2];
    __shared__ alignas(16) int16_t s_acc[2][L1];
    __shared__ uint32_t            s_transformed32[L1 / 4];

    const int tid = threadIdx.x;
    if (tid < 20)
    {
        reinterpret_cast<uint32_t*>(&s_pos)[tid] =
          reinterpret_cast<const uint32_t*>(&positions[posIdx])[tid];
    }
    if (tid < 2)
    {
        s_psqCount[tid] = 0;
        s_thrCount[tid] = 0;
    }
    __syncthreads();

    // Warps 0 and 1 (tid 0..63) build the 64-bit bitboards via __ballot_sync.
    if (tid < 64)
    {
        const uint8_t  pc     = s_pos.board[tid];
        const uint8_t  pt     = pc & 7;
        const int      warpId = tid >> 5;
        const int      lane   = tid & 31;
        const uint32_t mOcc   = __ballot_sync(0xFFFFFFFFu, pc != 0);
        const uint32_t mWPawn = __ballot_sync(0xFFFFFFFFu, pc == 1);
        const uint32_t mBPawn = __ballot_sync(0xFFFFFFFFu, pc == 9);
        const uint32_t mPawnT = __ballot_sync(0xFFFFFFFFu, pt == 2 || pt == 4);
        const uint32_t mMinT  = __ballot_sync(0xFFFFFFFFu, pt >= 1 && pt <= 4);
        const uint32_t mQrnT  = __ballot_sync(0xFFFFFFFFu, pt >= 1 && pt <= 5);
        const uint32_t mWQ    = __ballot_sync(0xFFFFFFFFu, pc == 5);
        const uint32_t mBQ    = __ballot_sync(0xFFFFFFFFu, pc == 13);
        const uint32_t mRQ    = __ballot_sync(0xFFFFFFFFu, pt == 4 || pt == 5);
        if (lane == 0)
        {
            s_bb[0][warpId] = mOcc;
            s_bb[1][warpId] = mWPawn;
            s_bb[2][warpId] = mBPawn;
            s_bb[3][warpId] = mPawnT;
            s_bb[4][warpId] = mMinT;
            s_bb[5][warpId] = mQrnT;
            s_bb[6][warpId] = mWQ;
            s_bb[7][warpId] = mBQ;
            s_bb[8][warpId] = mRQ;
        }
    }
    __syncthreads();

    auto load_bb = [&](int idx) -> uint64_t {
        return (static_cast<uint64_t>(s_bb[idx][1]) << 32) | static_cast<uint64_t>(s_bb[idx][0]);
    };

    const uint64_t occupied           = load_bb(0);
    const uint64_t wPawns             = load_bb(1);
    const uint64_t bPawns             = load_bb(2);
    const uint64_t pawnTargets        = load_bb(3);
    const uint64_t minorSliderTargets = load_bb(4);
    const uint64_t queenTargets       = load_bb(5);

    const int p  = tid >> 6;  // 0 = WHITE, 1 = BLACK
    const int sq = tid & 63;

    const bool hasEnemyQueen = (p == 0) ? ((s_bb[7][0] | s_bb[7][1]) != 0u)
                                        : ((s_bb[6][0] | s_bb[6][1]) != 0u);
    const bool hasHeavy      = (s_bb[8][0] | s_bb[8][1]) != 0u;
    const int  psqBlock      = hasEnemyQueen ? 2 : (hasHeavy ? 1 : 0);

    const uint32_t ksqP   = s_pos.ksq[p];
    const uint32_t flip   = 56u * static_cast<uint32_t>(p);
    const uint32_t orient = (((ksqP & 7u) < 4u) ? 7u : 0u) ^ flip;

    const uint8_t pc = s_pos.board[sq];
    const uint8_t pt = pc & 7;

    // 1. K32H3 PSQ feature extraction
    if (pc != 0)
    {
        const uint32_t kFlip      = ksqP ^ flip;
        const uint32_t kRank      = kFlip >> 3;
        const uint32_t kFile      = kFlip & 7u;
        const uint32_t kFileMir   = kFile < 4u ? kFile : (7u - kFile);
        const uint32_t kingBucket = ((7u - kRank) * 4u + kFileMir) * 704u;
        const uint32_t col        = pc >> 3;
        const uint32_t psi =
          (pt == 6) ? 640u : (((static_cast<uint32_t>(pt) - 1u) * 2u + (col ^ static_cast<uint32_t>(p))) * 64u);
        const uint32_t feat = static_cast<uint32_t>(psqBlock) * 22528u
                            + ((static_cast<uint32_t>(sq) ^ orient) + kingBucket + psi);
        const int outPos = atomicAdd(&s_psqCount[p], 1);
        if (outPos < MAX_PSQ_ACTIVE)
            s_psqFeat[p][outPos] = feat;
    }

    // 2. PP_3Wide pawn-pair feature extraction
    const uint64_t allPawns = wPawns | bPawns;
    const uint64_t sqBit    = 1ULL << sq;
    if ((allPawns & sqBit) != 0ULL)
    {
        const uint64_t higherMask = ~(sqBit | (sqBit - 1ULL));
        uint64_t       partners   = c_pawnPairBB[sq] & allPawns & higherMask;
        if (partners != 0ULL)
        {
            const uint32_t aCol    = static_cast<uint32_t>((bPawns >> sq) & 1ULL);
            const uint32_t aOrient = static_cast<uint32_t>(sq) ^ orient;
            const uint32_t aId     = 48u * (aCol ^ static_cast<uint32_t>(p)) + aOrient - 8u;
            while (partners != 0ULL)
            {
                const uint32_t to =
                  static_cast<uint32_t>(__ffsll(static_cast<long long>(partners)) - 1);
                partners &= partners - 1ULL;
                const uint32_t bCol    = static_cast<uint32_t>((bPawns >> to) & 1ULL);
                const uint32_t bOrient = to ^ orient;
                const uint32_t bId     = 48u * (bCol ^ static_cast<uint32_t>(p)) + bOrient - 8u;
                const uint32_t hi      = aId > bId ? aId : bId;
                const uint32_t lo      = aId < bId ? aId : bId;
                const uint32_t ppFeat  = (hi * (hi - 1u)) / 2u + lo + COMPACT_PP_BASE;
                const int      outPos  = atomicAdd(&s_thrCount[p], 1);
                if (outPos < MAX_THREAT_PP_ACTIVE)
                    s_thrFeat[p][outPos] = static_cast<uint16_t>(ppFeat);
            }
        }
    }

    // 3. FullThreats feature extraction
    if (pc != 0 && pt != 6)
    {
        uint64_t atk = 0ULL;
        if (pt == 1)
        {
            constexpr uint64_t fileABB = 0x0101010101010101ULL;
            constexpr uint64_t fileHBB = 0x8080808080808080ULL;
            if ((pc >> 3) == 0)
                atk = (((sqBit & ~fileHBB) << 9) | ((sqBit & ~fileABB) << 7)) & pawnTargets;
            else
                atk = (((sqBit & ~fileABB) >> 9) | ((sqBit & ~fileHBB) >> 7)) & pawnTargets;
        }
        else if (pt == 2)
        {
            atk = c_knightAttacks[sq] & queenTargets;
        }
        else if (pt == 3)
        {
            atk = gpu_bishop_attacks(sq, occupied) & minorSliderTargets;
        }
        else if (pt == 4)
        {
            atk = gpu_rook_attacks(sq, occupied) & minorSliderTargets;
        }
        else
        {
            atk = (gpu_bishop_attacks(sq, occupied) | gpu_rook_attacks(sq, occupied)) & queenTargets;
        }

        const uint32_t  fromOrient = static_cast<uint32_t>(sq) ^ orient;
        const uint32_t  swap       = 8u * static_cast<uint32_t>(p);
        const uint32_t  attkrO     = static_cast<uint32_t>(pc) ^ swap;
        const uint16_t* lut2Row    = threatLut2 + (static_cast<uint32_t>(pt) * 64u + fromOrient) * 64u;

        while (atk != 0ULL)
        {
            const uint32_t to =
              static_cast<uint32_t>(__ffsll(static_cast<long long>(atk)) - 1);
            atk &= atk - 1ULL;
            const uint32_t attacked = s_pos.board[to];
            const uint32_t toOrient = to ^ orient;
            const uint32_t attkdO   = attacked ^ swap;
            const uint32_t dir      = (fromOrient < toOrient) ? 1u : 0u;
            const uint32_t base     = __ldg(&threatLut1[(attkrO * 16u + attkdO) * 2u + dir]);
            if (base < COMPACT_THREAT_DIMS)
            {
                const uint32_t idx = base + static_cast<uint32_t>(__ldg(&lut2Row[toOrient]));
                if (idx < COMPACT_THREAT_DIMS)
                {
                    const int outPos = atomicAdd(&s_thrCount[p], 1);
                    if (outPos < MAX_THREAT_PP_ACTIVE)
                        s_thrFeat[p][outPos] = static_cast<uint16_t>(idx);
                }
            }
        }
    }

    __syncthreads();

    // 4. Vectorized int4 (LDG.E.128) accumulation across both perspectives in parallel
    const int elemBase = sq * 16;
    int16_t   acc[16];
    {
        const int4     b0    = __ldg(reinterpret_cast<const int4*>(net.ftBiases + elemBase));
        const int4     b1    = __ldg(reinterpret_cast<const int4*>(net.ftBiases + elemBase + 8));
        const int16_t* b0p   = reinterpret_cast<const int16_t*>(&b0);
        const int16_t* b1p   = reinterpret_cast<const int16_t*>(&b1);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            acc[k]     = b0p[k];
            acc[k + 8] = b1p[k];
        }
    }

    const int nPsq = s_psqCount[p] < MAX_PSQ_ACTIVE ? s_psqCount[p] : MAX_PSQ_ACTIVE;
    for (int i = 0; i < nPsq; ++i)
    {
        const std::size_t feat  = s_psqFeat[p][i];
        const int4        w     = __ldg(reinterpret_cast<const int4*>(net.psqWeights + feat * L1 + elemBase));
        const int8_t*     bytes = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
        for (int k = 0; k < 16; ++k)
            acc[k] = static_cast<int16_t>(acc[k] + static_cast<int32_t>(bytes[k]));
    }

    const int nThr = s_thrCount[p] < MAX_THREAT_PP_ACTIVE ? s_thrCount[p] : MAX_THREAT_PP_ACTIVE;
    for (int i = 0; i < nThr; ++i)
    {
        const std::size_t feat  = s_thrFeat[p][i];
        const int4        w     = __ldg(reinterpret_cast<const int4*>(net.threatAndPpWeights + feat * L1 + elemBase));
        const int8_t*     bytes = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
        for (int k = 0; k < 16; ++k)
            acc[k] = static_cast<int16_t>(acc[k] + static_cast<int32_t>(bytes[k]));
    }

#pragma unroll
    for (int k = 0; k < 16; ++k)
        s_acc[p][elemBase + k] = acc[k];

    __syncthreads();
    const int stm = static_cast<int>(s_pos.stm & 1u);
    pairwise_transform_128(s_acc, s_transformed32, stm, stm ^ 1, tid);
    __syncthreads();

    if (tid < 32)
    {
        const int32_t rawNnue =
          eval_mlp_warp(net, reinterpret_cast<const uint8_t*>(s_transformed32),
                        static_cast<int32_t>(s_pos.bucket), tid);
        if (tid == 0)
        {
            if (outRawNnue != nullptr)
                outRawNnue[posIdx] = rawNnue;
            if (outScaled != nullptr)
                outScaled[posIdx] = scale_evaluation_gpu(rawNnue, s_pos.material, s_pos.rule50);
        }
    }
}

}  // namespace

template<typename T>
struct StageBuffer {
    T*  dPtr = nullptr;
    T*  hPtr = nullptr;
    int cap  = 0;

    void release() {
        free_device(dPtr);
        free_host_pinned(hPtr);
        cap = 0;
    }
};

struct StreamSlot {
    std::atomic<bool> inUse{false};
    cudaStream_t      streams[PIPELINE_STAGES] = {nullptr, nullptr};

    StageBuffer<GpuMlpRequest>      mlp[PIPELINE_STAGES]{};
    StageBuffer<GpuFullRequest>     full[PIPELINE_STAGES]{};
    StageBuffer<GpuCompactPosition> compact[PIPELINE_STAGES]{};
    StageBuffer<int32_t>            outValues[PIPELINE_STAGES]{};
    StageBuffer<int32_t>            outScaled[PIPELINE_STAGES]{};

    int16_t*       d_parentAcc = nullptr;
    int16_t*       h_parentAcc = nullptr;
    GpuDeltaChild* d_deltaReqs = nullptr;
    GpuDeltaChild* h_deltaReqs = nullptr;
    int            deltaCap    = 0;

    void release_resources() {
        for (int s = 0; s < PIPELINE_STAGES; ++s)
        {
            if (streams[s] != nullptr)
            {
                cudaStreamSynchronize(streams[s]);
                cudaStreamDestroy(streams[s]);
                streams[s] = nullptr;
            }
            mlp[s].release();
            full[s].release();
            compact[s].release();
            outValues[s].release();
            outScaled[s].release();
        }
        free_device(d_parentAcc);
        free_host_pinned(h_parentAcc);
        free_device(d_deltaReqs);
        free_host_pinned(h_deltaReqs);
        deltaCap = 0;
        inUse.store(false, std::memory_order_release);
    }
};

struct ScopedStreamSlot {
    StreamSlot* slot = nullptr;
    explicit ScopedStreamSlot(StreamSlot* s) : slot(s) {}
    ~ScopedStreamSlot() {
        if (slot != nullptr)
            slot->inUse.store(false, std::memory_order_release);
    }
    ScopedStreamSlot(const ScopedStreamSlot&)            = delete;
    ScopedStreamSlot& operator=(const ScopedStreamSlot&) = delete;
};

struct CudaNnueBackend::Impl {
    GpuDeviceInfo     info{};
    std::atomic<bool> initialized{false};
    std::atomic<bool> networkLoaded{false};

    std::array<StreamSlot, CUDA_STREAM_POOL_SIZE> streamSlots{};
    cudaStream_t                                  persistentStream = nullptr;

    // Network weights in VRAM
    int16_t*    d_ftBiases           = nullptr;
    int8_t*     d_psqWeights         = nullptr;
    int8_t*     d_threatAndPpWeights = nullptr;
    int32_t*    d_fc0Biases          = nullptr;
    int32_t*    d_fc0WeightsPacked   = nullptr;
    int8_t*     d_fc0WeightsWmma     = nullptr;
    int32_t*    d_fc1Biases          = nullptr;
    int32_t*    d_fc1WeightsPacked   = nullptr;
    int32_t*    d_fc2Biases          = nullptr;
    int32_t*    d_fc2WeightsPacked   = nullptr;
    uint32_t    storedLayerStacks    = 0;
    std::size_t networkBytes         = 0;

    // Compact evaluation LUTs in VRAM
    uint32_t*   d_threatLut1         = nullptr;
    uint16_t*   d_threatLut2         = nullptr;

    // Zero-copy host-mapped buffers for persistent worker
    GpuPersistentSlot* h_slots    = nullptr;
    GpuPersistentSlot* d_slots    = nullptr;
    volatile uint32_t* h_stopFlag = nullptr;
    volatile uint32_t* d_stopFlag = nullptr;
    bool               persistentActive = false;

    DeviceNetworkView network_view() const {
        return DeviceNetworkView{
            d_ftBiases,
            d_psqWeights,
            d_threatAndPpWeights,
            d_fc0Biases,
            d_fc0WeightsPacked,
            d_fc0WeightsWmma,
            d_fc1Biases,
            d_fc1WeightsPacked,
            d_fc2Biases,
            d_fc2WeightsPacked,
            storedLayerStacks
        };
    }

    DeviceCompactLuts compact_luts_view() const {
        return DeviceCompactLuts{d_threatLut1, d_threatLut2};
    }

    void free_network() {
        networkLoaded.store(false, std::memory_order_release);
        free_device(d_ftBiases);
        free_device(d_psqWeights);
        free_device(d_threatAndPpWeights);
        free_device(d_fc0Biases);
        free_device(d_fc0WeightsPacked);
        free_device(d_fc0WeightsWmma);
        free_device(d_fc1Biases);
        free_device(d_fc1WeightsPacked);
        free_device(d_fc2Biases);
        free_device(d_fc2WeightsPacked);
        storedLayerStacks = 0;
        networkBytes      = 0;
    }

    template<typename DevT, typename HostT>
    static bool ensure_pair(DevT*&       dPtr,
                            HostT*&      hPtr,
                            int&         cap,
                            int          needed,
                            const char*  label,
                            std::string& errorOut) {
        if (needed <= cap)
            return true;
        const int newCap = std::max(needed, std::max(cap * 2, 256));
        free_device(dPtr);
        free_host_pinned(hPtr);
        cap = 0;
        if (!check_cuda(cudaMalloc(&dPtr, std::size_t(newCap) * sizeof(DevT)), label, errorOut))
            return false;
        if (!check_cuda(cudaHostAlloc(&hPtr, std::size_t(newCap) * sizeof(HostT), cudaHostAllocDefault),
                        label, errorOut))
        {
            free_device(dPtr);
            return false;
        }
        cap = newCap;
        return true;
    }

    StreamSlot* acquire_stream_slot() {
        for (;;)
        {
            for (int idx = 0; idx < CUDA_STREAM_POOL_SIZE; ++idx)
            {
                if (!streamSlots[idx].inUse.exchange(true, std::memory_order_acquire))
                    return &streamSlots[idx];
            }
            std::this_thread::yield();
        }
    }

    bool ensure_ready_device(std::string& errorOut) const {
        if (!initialized.load(std::memory_order_acquire)
            || !networkLoaded.load(std::memory_order_acquire))
        {
            errorOut = "CUDA NNUE backend is not ready.";
            return false;
        }
        return check_cuda(cudaSetDevice(info.deviceId), "cudaSetDevice", errorOut);
    }

    template<typename T>
    static bool ensure_stage(StageBuffer<T>& buf,
                             int             needed,
                             const char*     label,
                             std::string&    errorOut) {
        return ensure_pair(buf.dPtr, buf.hPtr, buf.cap, needed, label, errorOut);
    }

    static int pipeline_chunk_size(int count) {
        if (count < PIPELINE_MIN_COUNT)
            return count;
        return std::max(512, (count + 3) / 4);
    }

    static bool drain_stage(StreamSlot&  slot,
                            int          stage,
                            int          offset,
                            int          cnt,
                            int32_t*     outValues,
                            int32_t*     outScaled,
                            const char*  syncLabel,
                            std::string& errorOut) {
        if (cnt <= 0)
            return true;
        if (!check_cuda(cudaStreamSynchronize(slot.streams[stage]), syncLabel, errorOut))
            return false;
        if (outValues != nullptr)
            std::memcpy(outValues + offset, slot.outValues[stage].hPtr,
                        std::size_t(cnt) * sizeof(int32_t));
        if (outScaled != nullptr)
            std::memcpy(outScaled + offset, slot.outScaled[stage].hPtr,
                        std::size_t(cnt) * sizeof(int32_t));
        return true;
    }

    static bool finish_batch(StreamSlot&  slot,
                             int          count,
                             int32_t*     outValues,
                             const char*  d2hLabel,
                             const char*  syncLabel,
                             std::string& errorOut) {
        if (!check_cuda(cudaMemcpyAsync(slot.outValues[0].hPtr, slot.outValues[0].dPtr,
                                        std::size_t(count) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                        slot.streams[0]),
                        d2hLabel, errorOut))
            return false;
        return drain_stage(slot, 0, 0, count, outValues, nullptr, syncLabel, errorOut);
    }
};

std::vector<GpuDeviceInfo> query_cuda_devices() {
    std::vector<GpuDeviceInfo> devices;
    int                        count = 0;
    const cudaError_t          err   = cudaGetDeviceCount(&count);
    (void)cudaGetLastError();
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || err != cudaSuccess
        || count <= 0)
        return devices;

    for (int i = 0; i < count; ++i)
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
        {
            (void)cudaGetLastError();
            continue;
        }

        GpuDeviceInfo info;
        info.deviceId     = i;
        info.name         = prop.name;
        info.computeMajor = prop.major;
        info.computeMinor = prop.minor;
        info.smCount      = prop.multiProcessorCount;

        int clockKHz = 0;
        if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, i) == cudaSuccess)
            info.clockRateKHz = clockKHz;
        else
            (void)cudaGetLastError();

        info.totalGlobalMem = prop.totalGlobalMem;
        info.supportsDp4a   = (prop.major > 6) || (prop.major == 6 && prop.minor >= 1);
        info.supportsWmma   = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);

        int prevDev = 0;
        if (cudaGetDevice(&prevDev) == cudaSuccess && cudaSetDevice(i) == cudaSuccess)
        {
            std::size_t freeMem = 0, totalMem = 0;
            if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess)
                info.freeGlobalMem = freeMem;
            else
                (void)cudaGetLastError();
            cudaSetDevice(prevDev);
        }
        else
        {
            (void)cudaGetLastError();
        }
        devices.push_back(std::move(info));
    }
    return devices;
}

CudaNnueBackend::~CudaNnueBackend() { shutdown(); }

bool CudaNnueBackend::init(int deviceId, std::string& errorOut) {
    shutdown();
    (void)cudaGetLastError();

    int               count    = 0;
    const cudaError_t countErr = cudaGetDeviceCount(&count);
    (void)cudaGetLastError();
    if (countErr == cudaErrorNoDevice || countErr == cudaErrorInsufficientDriver || count <= 0)
    {
        errorOut = (countErr == cudaErrorInsufficientDriver)
                   ? "CUDA driver insufficient or unavailable; falling back to CPU"
                   : "No CUDA-capable GPU detected; falling back to CPU";
        return false;
    }
    if (countErr != cudaSuccess)
        return check_cuda(countErr, "cudaGetDeviceCount", errorOut);

    if (deviceId < 0 || deviceId >= count)
    {
        errorOut = "Invalid CUDA device index; falling back to CPU";
        return false;
    }

    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, deviceId), "cudaGetDeviceProperties", errorOut))
        return false;

    const bool supportsDp4a = (prop.major > 6) || (prop.major == 6 && prop.minor >= 1);
    if (!supportsDp4a)
    {
        errorOut = "GPU compute capability sm_" + std::to_string(prop.major) + "."
                 + std::to_string(prop.minor)
                 + " unsupported (requires sm_61+ for INT8 dp4a); falling back to CPU";
        (void)cudaGetLastError();
        return false;
    }
    if (!prop.canMapHostMemory)
    {
        errorOut = "Selected CUDA device does not support mapped host memory; falling back to CPU";
        return false;
    }

    const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceMapHost);
    if (flagErr != cudaSuccess && flagErr != cudaErrorSetOnActiveProcess)
        return check_cuda(flagErr, "cudaSetDeviceFlags", errorOut);
    (void)cudaGetLastError();

    if (!check_cuda(cudaSetDevice(deviceId), "cudaSetDevice", errorOut))
        return false;

    cudaFuncAttributes funcAttr{};
    const cudaError_t  imgErr = cudaFuncGetAttributes(&funcAttr, nnue_compact_eval_kernel);
    (void)cudaGetLastError();
    if (imgErr != cudaSuccess)
    {
        errorOut = "No compatible CUDA kernel image for sm_" + std::to_string(prop.major)
                 + std::to_string(prop.minor) + " (" + cudaGetErrorString(imgErr)
                 + "); falling back to CPU";
        return false;
    }

    impl_ = new Impl();
    impl_->info.deviceId       = deviceId;
    impl_->info.name           = prop.name;
    impl_->info.computeMajor   = prop.major;
    impl_->info.computeMinor   = prop.minor;
    impl_->info.smCount        = prop.multiProcessorCount;
    impl_->info.totalGlobalMem = prop.totalGlobalMem;
    impl_->info.supportsDp4a   = supportsDp4a;
    impl_->info.supportsWmma   = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);

    int clockKHz = 0;
    if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, deviceId) == cudaSuccess)
        impl_->info.clockRateKHz = clockKHz;
    else
        (void)cudaGetLastError();

    std::size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess)
        impl_->info.freeGlobalMem = freeMem;
    else
        (void)cudaGetLastError();

    for (auto& slot : impl_->streamSlots)
    {
        bool streamsOk = true;
        for (int s = 0; s < PIPELINE_STAGES; ++s)
        {
            if (!check_cuda(cudaStreamCreateWithFlags(&slot.streams[s], cudaStreamNonBlocking),
                            "cudaStreamCreate pool slot", errorOut))
            {
                streamsOk = false;
                break;
            }
        }
        if (!streamsOk
            || !check_cuda(cudaMalloc(&slot.d_parentAcc, 2 * L1 * sizeof(int16_t)),
                           "cudaMalloc slot parentAcc", errorOut)
            || !check_cuda(cudaHostAlloc(&slot.h_parentAcc, 2 * L1 * sizeof(int16_t),
                                         cudaHostAllocDefault),
                           "cudaHostAlloc slot parentAcc", errorOut))
        {
            shutdown();
            return false;
        }
    }

    if (!check_cuda(cudaStreamCreateWithFlags(&impl_->persistentStream, cudaStreamNonBlocking),
                    "cudaStreamCreate persistent", errorOut))
    {
        shutdown();
        return false;
    }

    if (!check_cuda(cudaHostAlloc(&impl_->h_slots,
                                  PERSISTENT_SLOT_COUNT * sizeof(GpuPersistentSlot),
                                  cudaHostAllocMapped),
                    "cudaHostAlloc slots", errorOut)
        || !check_cuda(cudaHostGetDevicePointer(&impl_->d_slots, impl_->h_slots, 0),
                       "cudaHostGetDevicePointer slots", errorOut))
    {
        shutdown();
        return false;
    }
    std::memset(impl_->h_slots, 0, PERSISTENT_SLOT_COUNT * sizeof(GpuPersistentSlot));

    uint32_t* stopRaw = nullptr;
    if (!check_cuda(cudaHostAlloc(&stopRaw, sizeof(uint32_t), cudaHostAllocMapped),
                    "cudaHostAlloc stopFlag", errorOut))
    {
        shutdown();
        return false;
    }
    impl_->h_stopFlag  = stopRaw;
    *impl_->h_stopFlag = 0;
    uint32_t* dStopRaw = nullptr;
    if (!check_cuda(cudaHostGetDevicePointer(&dStopRaw, stopRaw, 0),
                    "cudaHostGetDevicePointer stopFlag", errorOut))
    {
        shutdown();
        return false;
    }
    impl_->d_stopFlag = dStopRaw;

    // Upload compact-kernel geometry & threat LUTs once per device init
    {
        std::array<uint64_t, 64> hPawnPairBB{};
        std::array<uint64_t, 64> hKnightAttacks{};
        std::array<uint64_t, 64> hDiagMasks{};
        std::array<uint64_t, 64> hAntidiagMasks{};

        for (int sq = 0; sq < 64; ++sq)
        {
            const int r = sq >> 3;
            const int f = sq & 7;

            uint64_t pp = 0ULL;
            for (int r2 = 1; r2 <= 6; ++r2)
            {
                for (int df = -1; df <= 1; ++df)
                {
                    const int f2 = f + df;
                    if (f2 >= 0 && f2 < 8)
                    {
                        const int s2 = r2 * 8 + f2;
                        if (s2 != sq)
                            pp |= (1ULL << s2);
                    }
                }
            }
            hPawnPairBB[sq] = pp;

            uint64_t ka = 0ULL;
            for (int dr : {-2, -1, 1, 2})
            {
                for (int df : {-2, -1, 1, 2})
                {
                    if (std::abs(dr) + std::abs(df) == 3)
                    {
                        const int r2 = r + dr;
                        const int f2 = f + df;
                        if (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8)
                            ka |= (1ULL << (r2 * 8 + f2));
                    }
                }
            }
            hKnightAttacks[sq] = ka;

            uint64_t dm = 0ULL;
            uint64_t am = 0ULL;
            for (int r2 = 0; r2 < 8; ++r2)
            {
                for (int f2 = 0; f2 < 8; ++f2)
                {
                    const int s2 = r2 * 8 + f2;
                    if (s2 == sq)
                        continue;
                    if ((r2 - f2) == (r - f))
                        dm |= (1ULL << s2);
                    if ((r2 + f2) == (r + f))
                        am |= (1ULL << s2);
                }
            }
            hDiagMasks[sq]     = dm;
            hAntidiagMasks[sq] = am;
        }

        u32 hLut1[PIECE_NB][PIECE_NB][2]{};
        u16 hLut2[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB]{};
        Eval::NNUE::Features::FullThreats::copy_luts(hLut1, hLut2);

        const std::size_t lut1Count = sizeof(hLut1) / sizeof(uint32_t);
        const std::size_t lut2Count = sizeof(hLut2) / sizeof(uint16_t);

        if (!check_cuda(cudaMemcpyToSymbol(c_pawnPairBB, hPawnPairBB.data(), sizeof(hPawnPairBB)),
                        "copy c_pawnPairBB", errorOut)
            || !check_cuda(
              cudaMemcpyToSymbol(c_knightAttacks, hKnightAttacks.data(), sizeof(hKnightAttacks)),
              "copy c_knightAttacks", errorOut)
            || !check_cuda(cudaMemcpyToSymbol(c_diagMasks, hDiagMasks.data(), sizeof(hDiagMasks)),
                           "copy c_diagMasks", errorOut)
            || !check_cuda(
              cudaMemcpyToSymbol(c_antidiagMasks, hAntidiagMasks.data(), sizeof(hAntidiagMasks)),
              "copy c_antidiagMasks", errorOut)
            || !alloc_device(impl_->d_threatLut1, lut1Count, "alloc threatLut1", errorOut)
            || !alloc_device(impl_->d_threatLut2, lut2Count, "alloc threatLut2", errorOut)
            || !check_cuda(cudaMemcpy(impl_->d_threatLut1, hLut1, sizeof(hLut1),
                                      cudaMemcpyHostToDevice),
                           "copy threatLut1", errorOut)
            || !check_cuda(cudaMemcpy(impl_->d_threatLut2, hLut2, sizeof(hLut2),
                                      cudaMemcpyHostToDevice),
                           "copy threatLut2", errorOut))
        {
            shutdown();
            return false;
        }
    }

    impl_->initialized.store(true, std::memory_order_release);
    return true;
}

void CudaNnueBackend::shutdown() {
    if (impl_ == nullptr)
        return;

    impl_->initialized.store(false, std::memory_order_release);

    if (impl_->persistentActive)
    {
        signal_persistent_stop();
        if (impl_->persistentStream != nullptr)
            cudaStreamSynchronize(impl_->persistentStream);
        impl_->persistentActive = false;
    }

    for (auto& slot : impl_->streamSlots)
        slot.release_resources();

    if (impl_->persistentStream != nullptr)
    {
        cudaStreamDestroy(impl_->persistentStream);
        impl_->persistentStream = nullptr;
    }

    impl_->free_network();
    free_device(impl_->d_threatLut1);
    free_device(impl_->d_threatLut2);

    free_host_pinned(impl_->h_slots);
    impl_->d_slots = nullptr;
    if (impl_->h_stopFlag != nullptr)
    {
        cudaFreeHost(const_cast<uint32_t*>(impl_->h_stopFlag));
        impl_->h_stopFlag = nullptr;
        impl_->d_stopFlag = nullptr;
    }

    delete impl_;
    impl_ = nullptr;
    (void)cudaGetLastError();
}

bool CudaNnueBackend::upload_network_raw(const int16_t*        ftBiases,
                                         std::size_t           ftBiasesCount,
                                         const int8_t*         psqWeights,
                                         std::size_t           psqWeightsCount,
                                         const int8_t*         threatAndPpWeights,
                                         std::size_t           threatAndPpWeightsCount,
                                         uint32_t              storedLayerStacks,
                                         const int32_t* const* fc0Biases,
                                         const int8_t* const*  fc0Weights,
                                         const int32_t* const* fc1Biases,
                                         const int8_t* const*  fc1Weights,
                                         const int32_t* const* fc2Biases,
                                         const int8_t* const*  fc2Weights,
                                         std::string&          errorOut) {
    if (impl_ == nullptr || !impl_->initialized.load(std::memory_order_acquire))
    {
        errorOut = "CUDA backend is not initialized.";
        return false;
    }
    if (ftBiasesCount != L1 || psqWeightsCount != std::size_t(PSQ_DIMS) * L1
        || threatAndPpWeightsCount != std::size_t(THREAT_PP_DIMS) * L1 || storedLayerStacks == 0
        || storedLayerStacks > MAX_LAYER_STACKS)
    {
        errorOut = "Unexpected NNUE network tensor dimensions.";
        return false;
    }

    if (!check_cuda(cudaSetDevice(impl_->info.deviceId), "cudaSetDevice upload", errorOut))
        return false;

    impl_->free_network();

    const std::vector<int32_t> fc0B = gather_layer_biases(fc0Biases, storedLayerStacks, L2);
    const std::vector<int32_t> fc0W = pack_layer_weights(fc0Weights, storedLayerStacks, L1, L2);
    const std::vector<int32_t> fc1B = gather_layer_biases(fc1Biases, storedLayerStacks, L3);
    const std::vector<int32_t> fc1W = pack_layer_weights(fc1Weights, storedLayerStacks, L2 * 2, L3);
    const std::vector<int32_t> fc2B = gather_layer_biases(fc2Biases, storedLayerStacks, 1);
    const std::vector<int32_t> fc2W =
      pack_layer_weights(fc2Weights, storedLayerStacks, L2 * 2 + L3 * 2, 1);

    std::vector<int8_t> fc0Wmma;
    if (impl_->info.supportsWmma)
    {
        fc0Wmma.resize(std::size_t(storedLayerStacks) * L2 * L1);
        for (uint32_t b = 0; b < storedLayerStacks; ++b)
            std::memcpy(fc0Wmma.data() + std::size_t(b) * L2 * L1, fc0Weights[b],
                        std::size_t(L2) * L1 * sizeof(int8_t));
    }

    const bool ok =
      alloc_device(impl_->d_ftBiases, ftBiasesCount, "alloc ftBiases", errorOut)
      && alloc_device(impl_->d_psqWeights, psqWeightsCount, "alloc psqWeights", errorOut)
      && alloc_device(impl_->d_threatAndPpWeights, threatAndPpWeightsCount,
                      "alloc threatAndPpWeights", errorOut)
      && alloc_device(impl_->d_fc0Biases, fc0B.size(), "alloc fc0Biases", errorOut)
      && alloc_device(impl_->d_fc0WeightsPacked, fc0W.size(), "alloc fc0Weights", errorOut)
      && (!impl_->info.supportsWmma
          || alloc_device(impl_->d_fc0WeightsWmma, fc0Wmma.size(), "alloc fc0WeightsWmma", errorOut))
      && alloc_device(impl_->d_fc1Biases, fc1B.size(), "alloc fc1Biases", errorOut)
      && alloc_device(impl_->d_fc1WeightsPacked, fc1W.size(), "alloc fc1Weights", errorOut)
      && alloc_device(impl_->d_fc2Biases, fc2B.size(), "alloc fc2Biases", errorOut)
      && alloc_device(impl_->d_fc2WeightsPacked, fc2W.size(), "alloc fc2Weights", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_ftBiases, ftBiases, ftBiasesCount * sizeof(int16_t),
                               cudaMemcpyHostToDevice),
                    "copy ftBiases", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_psqWeights, psqWeights, psqWeightsCount * sizeof(int8_t),
                               cudaMemcpyHostToDevice),
                    "copy psqWeights", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_threatAndPpWeights, threatAndPpWeights,
                               threatAndPpWeightsCount * sizeof(int8_t), cudaMemcpyHostToDevice),
                    "copy threatAndPpWeights", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_fc0Biases, fc0B.data(), fc0B.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice),
                    "copy fc0Biases", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_fc0WeightsPacked, fc0W.data(),
                               fc0W.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                    "copy fc0Weights", errorOut)
      && (!impl_->info.supportsWmma
          || check_cuda(cudaMemcpy(impl_->d_fc0WeightsWmma, fc0Wmma.data(),
                                   fc0Wmma.size() * sizeof(int8_t), cudaMemcpyHostToDevice),
                        "copy fc0WeightsWmma", errorOut))
      && check_cuda(cudaMemcpy(impl_->d_fc1Biases, fc1B.data(), fc1B.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice),
                    "copy fc1Biases", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_fc1WeightsPacked, fc1W.data(),
                               fc1W.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                    "copy fc1Weights", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_fc2Biases, fc2B.data(), fc2B.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice),
                    "copy fc2Biases", errorOut)
      && check_cuda(cudaMemcpy(impl_->d_fc2WeightsPacked, fc2W.data(),
                               fc2W.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                    "copy fc2Weights", errorOut);

    if (!ok)
    {
        impl_->free_network();
        return false;
    }

    impl_->storedLayerStacks = storedLayerStacks;
    impl_->networkBytes = ftBiasesCount * sizeof(int16_t) + psqWeightsCount * sizeof(int8_t)
                        + threatAndPpWeightsCount * sizeof(int8_t)
                        + (fc0B.size() + fc0W.size() + fc1B.size() + fc1W.size() + fc2B.size()
                           + fc2W.size())
                            * sizeof(int32_t)
                        + fc0Wmma.size() * sizeof(int8_t);
    impl_->networkLoaded.store(true, std::memory_order_release);
    return true;
}

bool CudaNnueBackend::eval_batch_mlp(const GpuMlpRequest* requests,
                                     int                  count,
                                     int32_t*             outValues,
                                     std::string&         errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }
    if (count <= 0)
        return true;

    ScopedStreamSlot guard(impl_->acquire_stream_slot());
    StreamSlot&      slot = *guard.slot;

    const int chunkSize = Impl::pipeline_chunk_size(count);
    const int numStages = (count >= PIPELINE_MIN_COUNT) ? PIPELINE_STAGES : 1;
    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::ensure_stage(slot.mlp[s], chunkSize, "alloc mlpReqs", errorOut)
            || !Impl::ensure_stage(slot.outValues[s], chunkSize, "alloc outValues", errorOut))
            return false;
    }

    int inflightOff[PIPELINE_STAGES] = {0, 0};
    int inflightCnt[PIPELINE_STAGES] = {0, 0};
    int stage                        = 0;

    for (int offset = 0; offset < count; offset += chunkSize)
    {
        const int n = std::min(chunkSize, count - offset);
        if (inflightCnt[stage] > 0
            && !Impl::drain_stage(slot, stage, inflightOff[stage], inflightCnt[stage], outValues,
                                  nullptr, "sync mlp", errorOut))
            return false;

        std::memcpy(slot.mlp[stage].hPtr, requests + offset, std::size_t(n) * sizeof(GpuMlpRequest));
        if (!check_cuda(cudaMemcpyAsync(slot.mlp[stage].dPtr, slot.mlp[stage].hPtr,
                                        std::size_t(n) * sizeof(GpuMlpRequest),
                                        cudaMemcpyHostToDevice, slot.streams[stage]),
                        "H2D mlpReqs", errorOut))
            return false;

        const int blocks = (n + MLP_WARPS_PER_BLOCK - 1) / MLP_WARPS_PER_BLOCK;
        nnue_mlp_warp_kernel<<<blocks, MLP_WARPS_PER_BLOCK * 32, 0, slot.streams[stage]>>>(
          impl_->network_view(), slot.mlp[stage].dPtr, n, slot.outValues[stage].dPtr);
        if (!check_cuda(cudaGetLastError(), "nnue_mlp_warp_kernel launch", errorOut)
            || !check_cuda(cudaMemcpyAsync(slot.outValues[stage].hPtr, slot.outValues[stage].dPtr,
                                           std::size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           slot.streams[stage]),
                           "D2H mlp outValues", errorOut))
            return false;

        inflightOff[stage] = offset;
        inflightCnt[stage] = n;
        if (numStages > 1)
            stage ^= 1;
    }

    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::drain_stage(slot, s, inflightOff[s], inflightCnt[s], outValues, nullptr,
                               "sync mlp", errorOut))
            return false;
    }
    return true;
}

bool CudaNnueBackend::eval_batch_mlp_wmma(const GpuMlpRequest* requests,
                                          int                  count,
                                          int32_t*             outValues,
                                          std::string&         errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }
    if (count <= 0)
        return true;

    if (!impl_->info.supportsWmma || impl_->d_fc0WeightsWmma == nullptr || count < WMMA_MIN_BATCH)
        return eval_batch_mlp(requests, count, outValues, errorOut);

    // Counting-sort indices by bucket directly into pinned staging memory; route <16 tails to dp4a.
    const int numBuckets = static_cast<int>(impl_->storedLayerStacks);
    int       counts[MAX_LAYER_STACKS]{};
    int       fullEnd[MAX_LAYER_STACKS]{};
    int       cursor[MAX_LAYER_STACKS]{};
    int       tailCursor[MAX_LAYER_STACKS]{};

    for (int i = 0; i < count; ++i)
        ++counts[std::clamp(requests[i].bucket, 0, numBuckets - 1)];

    int nWmma = 0;
    int nTail = 0;
    for (int b = 0; b < numBuckets; ++b)
    {
        const int full = (counts[b] / WMMA_TILE) * WMMA_TILE;
        cursor[b]      = nWmma;
        fullEnd[b]     = nWmma + full;
        tailCursor[b]  = nTail;
        nWmma += full;
        nTail += (counts[b] - full);
    }

    ScopedStreamSlot guard(impl_->acquire_stream_slot());
    StreamSlot&      slot = *guard.slot;
    if (nWmma > 0
        && (!Impl::ensure_stage(slot.mlp[0], nWmma, "alloc wmma mlpReqs", errorOut)
            || !Impl::ensure_stage(slot.outValues[0], nWmma, "alloc wmma outValues", errorOut)))
        return false;

    std::vector<int>           tileOrigIdx(static_cast<std::size_t>(nWmma));
    std::vector<GpuMlpRequest> tailReqs(static_cast<std::size_t>(nTail));
    std::vector<int>           tailOrigIdx(static_cast<std::size_t>(nTail));

    for (int i = 0; i < count; ++i)
    {
        const int b = std::clamp(requests[i].bucket, 0, numBuckets - 1);
        if (cursor[b] < fullEnd[b])
        {
            const int dst            = cursor[b]++;
            tileOrigIdx[dst]         = i;
            slot.mlp[0].hPtr[dst]    = requests[i];
        }
        else
        {
            const int dst      = tailCursor[b]++;
            tailOrigIdx[dst]   = i;
            tailReqs[dst]      = requests[i];
        }
    }

    if (nWmma > 0)
    {
        const int nTiles = nWmma / WMMA_TILE;
        if (!check_cuda(cudaMemcpyAsync(slot.mlp[0].dPtr, slot.mlp[0].hPtr,
                                        std::size_t(nWmma) * sizeof(GpuMlpRequest),
                                        cudaMemcpyHostToDevice, slot.streams[0]),
                        "H2D wmma mlpReqs", errorOut))
            return false;

        nnue_mlp_wmma_kernel<<<nTiles, 64, 0, slot.streams[0]>>>(
          impl_->network_view(), slot.mlp[0].dPtr, nTiles, slot.outValues[0].dPtr);
        if (!check_cuda(cudaGetLastError(), "nnue_mlp_wmma_kernel launch", errorOut)
            || !check_cuda(cudaMemcpyAsync(slot.outValues[0].hPtr, slot.outValues[0].dPtr,
                                           std::size_t(nWmma) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, slot.streams[0]),
                           "D2H wmma outValues", errorOut)
            || !check_cuda(cudaStreamSynchronize(slot.streams[0]), "sync wmma", errorOut))
            return false;

        for (int i = 0; i < nWmma; ++i)
            outValues[tileOrigIdx[i]] = slot.outValues[0].hPtr[i];
    }

    if (nTail > 0)
    {
        std::vector<int32_t> tailOut(static_cast<std::size_t>(nTail));
        if (!eval_batch_mlp(tailReqs.data(), nTail, tailOut.data(), errorOut))
            return false;
        for (int i = 0; i < nTail; ++i)
            outValues[tailOrigIdx[i]] = tailOut[i];
    }
    return true;
}

bool CudaNnueBackend::eval_batch_full(const GpuFullRequest* requests,
                                      int                   count,
                                      int32_t*              outValues,
                                      std::string&          errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }
    if (count <= 0)
        return true;

    ScopedStreamSlot guard(impl_->acquire_stream_slot());
    StreamSlot&      slot = *guard.slot;

    const int chunkSize = Impl::pipeline_chunk_size(count);
    const int numStages = (count >= PIPELINE_MIN_COUNT) ? PIPELINE_STAGES : 1;
    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::ensure_stage(slot.full[s], chunkSize, "alloc fullReqs", errorOut)
            || !Impl::ensure_stage(slot.outValues[s], chunkSize, "alloc outValues", errorOut))
            return false;
    }

    int inflightOff[PIPELINE_STAGES] = {0, 0};
    int inflightCnt[PIPELINE_STAGES] = {0, 0};
    int stage                        = 0;

    for (int offset = 0; offset < count; offset += chunkSize)
    {
        const int n = std::min(chunkSize, count - offset);
        if (inflightCnt[stage] > 0
            && !Impl::drain_stage(slot, stage, inflightOff[stage], inflightCnt[stage], outValues,
                                  nullptr, "sync full", errorOut))
            return false;

        std::memcpy(slot.full[stage].hPtr, requests + offset,
                    std::size_t(n) * sizeof(GpuFullRequest));
        if (!check_cuda(cudaMemcpyAsync(slot.full[stage].dPtr, slot.full[stage].hPtr,
                                        std::size_t(n) * sizeof(GpuFullRequest),
                                        cudaMemcpyHostToDevice, slot.streams[stage]),
                        "H2D fullReqs", errorOut))
            return false;

        nnue_full_eval_kernel<<<n, BLOCK_THREADS, 0, slot.streams[stage]>>>(
          impl_->network_view(), slot.full[stage].dPtr, n, slot.outValues[stage].dPtr);
        if (!check_cuda(cudaGetLastError(), "nnue_full_eval_kernel launch", errorOut)
            || !check_cuda(cudaMemcpyAsync(slot.outValues[stage].hPtr, slot.outValues[stage].dPtr,
                                           std::size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           slot.streams[stage]),
                           "D2H full outValues", errorOut))
            return false;

        inflightOff[stage] = offset;
        inflightCnt[stage] = n;
        if (numStages > 1)
            stage ^= 1;
    }

    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::drain_stage(slot, s, inflightOff[s], inflightCnt[s], outValues, nullptr,
                               "sync full", errorOut))
            return false;
    }
    return true;
}

bool CudaNnueBackend::eval_delta_batch(const int16_t*       parentAcc,
                                       const GpuDeltaChild* children,
                                       int                  count,
                                       int32_t*             outValues,
                                       std::string&         errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }
    if (count <= 0)
        return true;

    ScopedStreamSlot guard(impl_->acquire_stream_slot());
    StreamSlot&      slot = *guard.slot;

    if (!Impl::ensure_pair(slot.d_deltaReqs, slot.h_deltaReqs, slot.deltaCap, count,
                           "alloc deltaReqs", errorOut)
        || !Impl::ensure_stage(slot.outValues[0], count, "alloc outValues", errorOut))
        return false;

    std::memcpy(slot.h_parentAcc, parentAcc, 2 * L1 * sizeof(int16_t));
    std::memcpy(slot.h_deltaReqs, children, std::size_t(count) * sizeof(GpuDeltaChild));

    if (!check_cuda(cudaMemcpyAsync(slot.d_parentAcc, slot.h_parentAcc,
                                    2 * L1 * sizeof(int16_t), cudaMemcpyHostToDevice,
                                    slot.streams[0]),
                    "H2D parentAcc", errorOut)
        || !check_cuda(cudaMemcpyAsync(slot.d_deltaReqs, slot.h_deltaReqs,
                                       std::size_t(count) * sizeof(GpuDeltaChild),
                                       cudaMemcpyHostToDevice, slot.streams[0]),
                       "H2D deltaReqs", errorOut))
        return false;

    nnue_delta_batch_kernel<<<count, BLOCK_THREADS, 0, slot.streams[0]>>>(
      impl_->network_view(), slot.d_parentAcc, slot.d_deltaReqs, count, slot.outValues[0].dPtr);
    if (!check_cuda(cudaGetLastError(), "nnue_delta_batch_kernel launch", errorOut))
        return false;

    return Impl::finish_batch(slot, count, outValues, "D2H delta outValues", "sync delta", errorOut);
}

bool CudaNnueBackend::eval_batch_compact(const GpuCompactPosition* positions,
                                         int                       count,
                                         int32_t*                  outRawNnue,
                                         int32_t*                  outScaled,
                                         std::string&              errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }
    if (count <= 0)
        return true;

    ScopedStreamSlot guard(impl_->acquire_stream_slot());
    StreamSlot&      slot = *guard.slot;

    const int chunkSize = Impl::pipeline_chunk_size(count);
    const int numStages = (count >= PIPELINE_MIN_COUNT) ? PIPELINE_STAGES : 1;
    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::ensure_stage(slot.compact[s], chunkSize, "alloc compactReqs", errorOut))
            return false;
        if (outRawNnue != nullptr
            && !Impl::ensure_stage(slot.outValues[s], chunkSize, "alloc compact outRawNnue",
                                   errorOut))
            return false;
        if (outScaled != nullptr
            && !Impl::ensure_stage(slot.outScaled[s], chunkSize, "alloc compact outScaled",
                                   errorOut))
            return false;
    }

    int inflightOff[PIPELINE_STAGES] = {0, 0};
    int inflightCnt[PIPELINE_STAGES] = {0, 0};
    int stage                        = 0;

    for (int offset = 0; offset < count; offset += chunkSize)
    {
        const int n = std::min(chunkSize, count - offset);
        if (inflightCnt[stage] > 0
            && !Impl::drain_stage(slot, stage, inflightOff[stage], inflightCnt[stage], outRawNnue,
                                  outScaled, "sync compact", errorOut))
            return false;

        std::memcpy(slot.compact[stage].hPtr, positions + offset,
                    std::size_t(n) * sizeof(GpuCompactPosition));
        if (!check_cuda(cudaMemcpyAsync(slot.compact[stage].dPtr, slot.compact[stage].hPtr,
                                        std::size_t(n) * sizeof(GpuCompactPosition),
                                        cudaMemcpyHostToDevice, slot.streams[stage]),
                        "H2D compactReqs", errorOut))
            return false;

        nnue_compact_eval_kernel<<<n, BLOCK_THREADS, 0, slot.streams[stage]>>>(
          impl_->network_view(), impl_->d_threatLut1, impl_->d_threatLut2,
          slot.compact[stage].dPtr, n, outRawNnue != nullptr ? slot.outValues[stage].dPtr : nullptr,
          outScaled != nullptr ? slot.outScaled[stage].dPtr : nullptr);
        if (!check_cuda(cudaGetLastError(), "nnue_compact_eval_kernel launch", errorOut))
            return false;

        if (outRawNnue != nullptr
            && !check_cuda(cudaMemcpyAsync(slot.outValues[stage].hPtr, slot.outValues[stage].dPtr,
                                           std::size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           slot.streams[stage]),
                           "D2H compact outRawNnue", errorOut))
            return false;

        if (outScaled != nullptr
            && !check_cuda(cudaMemcpyAsync(slot.outScaled[stage].hPtr, slot.outScaled[stage].dPtr,
                                           std::size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           slot.streams[stage]),
                           "D2H compact outScaled", errorOut))
            return false;

        inflightOff[stage] = offset;
        inflightCnt[stage] = n;
        if (numStages > 1)
            stage ^= 1;
    }

    for (int s = 0; s < numStages; ++s)
    {
        if (!Impl::drain_stage(slot, s, inflightOff[s], inflightCnt[s], outRawNnue, outScaled,
                               "sync compact", errorOut))
            return false;
    }
    return true;
}

GpuPersistentSlot* CudaNnueBackend::persistent_slots() {
    return impl_ != nullptr ? impl_->h_slots : nullptr;
}

int CudaNnueBackend::persistent_slot_count() const {
    return (impl_ != nullptr && impl_->initialized.load(std::memory_order_acquire))
           ? PERSISTENT_SLOT_COUNT
           : 0;
}

bool CudaNnueBackend::launch_persistent_slice(int maxSliceMs, std::string& errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }

    const int sliceMs   = maxSliceMs > 0 ? maxSliceMs : PERSISTENT_SLICE_MS;
    const int clampedMs = std::clamp(sliceMs, 1, MAX_PERSISTENT_SLICE_MS);
    const int clockKHz  = impl_->info.clockRateKHz > 0 ? impl_->info.clockRateKHz : 1500000;
    const uint64_t maxCycles = static_cast<uint64_t>(clampedMs) * static_cast<uint64_t>(clockKHz);

    *impl_->h_stopFlag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    nnue_persistent_worker_kernel<<<PERSISTENT_GRID_BLOCKS, BLOCK_THREADS, 0,
                                    impl_->persistentStream>>>(
      impl_->network_view(), impl_->d_slots, PERSISTENT_SLOT_COUNT, impl_->d_stopFlag, maxCycles);
    if (!check_cuda(cudaGetLastError(), "nnue_persistent_worker_kernel launch", errorOut))
        return false;

    impl_->persistentActive = true;
    return true;
}

void CudaNnueBackend::signal_persistent_stop() {
    if (impl_ == nullptr || impl_->h_stopFlag == nullptr)
        return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *impl_->h_stopFlag = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool CudaNnueBackend::wait_persistent_slice(std::string& errorOut) {
    if (impl_ == nullptr || !impl_->persistentActive)
        return true;

    const bool ok =
      check_cuda(cudaStreamSynchronize(impl_->persistentStream), "sync persistent", errorOut);
    impl_->persistentActive = false;
    return ok;
}

const GpuDeviceInfo& CudaNnueBackend::device_info() const {
    static const GpuDeviceInfo empty{};
    return impl_ != nullptr ? impl_->info : empty;
}

std::size_t CudaNnueBackend::vram_network_bytes() const {
    return impl_ != nullptr ? impl_->networkBytes : 0;
}

bool CudaNnueBackend::is_ready() const {
    return impl_ != nullptr && impl_->initialized.load(std::memory_order_acquire)
        && impl_->networkLoaded.load(std::memory_order_acquire);
}

}  // namespace Stockfish::GPU
