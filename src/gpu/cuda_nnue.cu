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

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace Stockfish::GPU {

namespace {

constexpr int MLP_WARPS_PER_BLOCK = 8;
constexpr int BLOCK_THREADS       = 128;

struct DeviceNetworkView {
    const int16_t* ftBiases;
    const int8_t*  psqWeights;
    const int8_t*  threatAndPpWeights;
    const int32_t* fc0Biases;
    const int32_t* fc0WeightsPacked;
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

    const int64_t fc0_64  = static_cast<int64_t>(fc0Acc);
    const int64_t sqr0_64 = (fc0_64 * fc0_64) >> 21;
    const uint32_t sqr0   = static_cast<uint32_t>(sqr0_64 > 127 ? 127 : sqr0_64);
    const int32_t  c0     = fc0Acc >> 7;
    const uint32_t clip0  = static_cast<uint32_t>(c0 < 0 ? 0 : (c0 > 127 ? 127 : c0));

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

                for (int s = blockIdx.x; s < slotCount; s += gridDim.x)
                {
                    if (__ldcv(const_cast<const uint32_t*>(&slots[s].state)) == SLOT_READY)
                    {
                        __threadfence_system();
                        slots[s].state = SLOT_BUSY;
                        s_slotIdx      = s;
                        s_kind         = __ldcv(&slots[s].kind);
                        break;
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

}  // namespace

struct CudaNnueBackend::Impl {
    GpuDeviceInfo info{};
    bool          initialized   = false;
    bool          networkLoaded = false;

    cudaStream_t batchStream      = nullptr;
    cudaStream_t persistentStream = nullptr;

    // Network weights in VRAM
    int16_t*    d_ftBiases           = nullptr;
    int8_t*     d_psqWeights         = nullptr;
    int8_t*     d_threatAndPpWeights = nullptr;
    int32_t*    d_fc0Biases          = nullptr;
    int32_t*    d_fc0WeightsPacked   = nullptr;
    int32_t*    d_fc1Biases          = nullptr;
    int32_t*    d_fc1WeightsPacked   = nullptr;
    int32_t*    d_fc2Biases          = nullptr;
    int32_t*    d_fc2WeightsPacked   = nullptr;
    uint32_t    storedLayerStacks    = 0;
    std::size_t networkBytes         = 0;

    // Scratch buffers for batch evaluation
    GpuMlpRequest*  d_mlpReqs    = nullptr;
    GpuMlpRequest*  h_mlpReqs    = nullptr;
    int             mlpCap       = 0;

    GpuFullRequest* d_fullReqs   = nullptr;
    GpuFullRequest* h_fullReqs   = nullptr;
    int             fullCap      = 0;

    int16_t*        d_parentAcc  = nullptr;
    int16_t*        h_parentAcc  = nullptr;
    GpuDeltaChild*  d_deltaReqs  = nullptr;
    GpuDeltaChild*  h_deltaReqs  = nullptr;
    int             deltaCap     = 0;

    int32_t*        d_outValues  = nullptr;
    int32_t*        h_outValues  = nullptr;
    int             outCap       = 0;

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
            d_fc1Biases,
            d_fc1WeightsPacked,
            d_fc2Biases,
            d_fc2WeightsPacked,
            storedLayerStacks
        };
    }

    void free_network() {
        free_device(d_ftBiases);
        free_device(d_psqWeights);
        free_device(d_threatAndPpWeights);
        free_device(d_fc0Biases);
        free_device(d_fc0WeightsPacked);
        free_device(d_fc1Biases);
        free_device(d_fc1WeightsPacked);
        free_device(d_fc2Biases);
        free_device(d_fc2WeightsPacked);
        storedLayerStacks = 0;
        networkBytes      = 0;
        networkLoaded     = false;
    }

    template<typename DevT, typename HostT>
    bool ensure_pair(DevT*&      dPtr,
                     HostT*&     hPtr,
                     int&        cap,
                     int         needed,
                     const char* label,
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

    bool ensure_out_cap(int needed, std::string& errorOut) {
        return ensure_pair(d_outValues, h_outValues, outCap, needed, "alloc outValues", errorOut);
    }

    bool ensure_ready_device(std::string& errorOut) const {
        if (!initialized || !networkLoaded)
        {
            errorOut = "CUDA NNUE backend is not ready.";
            return false;
        }
        return check_cuda(cudaSetDevice(info.deviceId), "cudaSetDevice", errorOut);
    }
};

std::vector<GpuDeviceInfo> query_cuda_devices() {
    std::vector<GpuDeviceInfo> devices;
    int                        count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        return devices;

    for (int i = 0; i < count; ++i)
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
            continue;

        GpuDeviceInfo info;
        info.deviceId     = i;
        info.name         = prop.name;
        info.computeMajor = prop.major;
        info.computeMinor = prop.minor;
        info.smCount      = prop.multiProcessorCount;

        int clockKHz = 0;
        if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, i) == cudaSuccess)
            info.clockRateKHz = clockKHz;

        info.totalGlobalMem = prop.totalGlobalMem;
        info.supportsDp4a   = (prop.major > 6) || (prop.major == 6 && prop.minor >= 1);

        int prevDev = 0;
        if (cudaGetDevice(&prevDev) == cudaSuccess && cudaSetDevice(i) == cudaSuccess)
        {
            std::size_t freeMem = 0, totalMem = 0;
            if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess)
                info.freeGlobalMem = freeMem;
            cudaSetDevice(prevDev);
        }
        devices.push_back(std::move(info));
    }
    return devices;
}

CudaNnueBackend::~CudaNnueBackend() { shutdown(); }

bool CudaNnueBackend::init(int deviceId, std::string& errorOut) {
    shutdown();

    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount", errorOut) || count <= 0)
    {
        if (errorOut.empty())
            errorOut = "No CUDA-capable GPU detected.";
        return false;
    }
    if (deviceId < 0 || deviceId >= count)
    {
        errorOut = "Invalid CUDA device index.";
        return false;
    }

    const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceMapHost);
    if (flagErr != cudaSuccess && flagErr != cudaErrorSetOnActiveProcess)
    {
        check_cuda(flagErr, "cudaSetDeviceFlags", errorOut);
        return false;
    }
    if (!check_cuda(cudaSetDevice(deviceId), "cudaSetDevice", errorOut))
        return false;

    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, deviceId), "cudaGetDeviceProperties", errorOut))
        return false;
    if (!prop.canMapHostMemory)
    {
        errorOut = "Selected CUDA device does not support mapped host memory.";
        return false;
    }

    impl_ = new Impl();
    impl_->info.deviceId       = deviceId;
    impl_->info.name           = prop.name;
    impl_->info.computeMajor   = prop.major;
    impl_->info.computeMinor   = prop.minor;
    impl_->info.smCount        = prop.multiProcessorCount;
    impl_->info.totalGlobalMem = prop.totalGlobalMem;
    impl_->info.supportsDp4a   = (prop.major > 6) || (prop.major == 6 && prop.minor >= 1);

    int clockKHz = 0;
    if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, deviceId) == cudaSuccess)
        impl_->info.clockRateKHz = clockKHz;

    std::size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess)
        impl_->info.freeGlobalMem = freeMem;

    if (!impl_->info.supportsDp4a)
    {
        errorOut = "CUDA device does not support __dp4a (requires SM >= 6.1).";
        shutdown();
        return false;
    }

    if (!check_cuda(cudaStreamCreateWithFlags(&impl_->batchStream, cudaStreamNonBlocking),
                    "cudaStreamCreate batch", errorOut)
        || !check_cuda(cudaStreamCreateWithFlags(&impl_->persistentStream, cudaStreamNonBlocking),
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
    impl_->h_stopFlag = stopRaw;
    *impl_->h_stopFlag = 0;
    uint32_t* dStopRaw = nullptr;
    if (!check_cuda(cudaHostGetDevicePointer(&dStopRaw, stopRaw, 0),
                    "cudaHostGetDevicePointer stopFlag", errorOut))
    {
        shutdown();
        return false;
    }
    impl_->d_stopFlag = dStopRaw;

    if (!check_cuda(cudaMalloc(&impl_->d_parentAcc, 2 * L1 * sizeof(int16_t)),
                    "cudaMalloc parentAcc", errorOut)
        || !check_cuda(cudaHostAlloc(&impl_->h_parentAcc, 2 * L1 * sizeof(int16_t),
                                     cudaHostAllocDefault),
                       "cudaHostAlloc parentAcc", errorOut))
    {
        shutdown();
        return false;
    }

    impl_->initialized = true;
    return true;
}

void CudaNnueBackend::shutdown() {
    if (impl_ == nullptr)
        return;

    if (impl_->persistentActive)
    {
        signal_persistent_stop();
        if (impl_->persistentStream != nullptr)
            cudaStreamSynchronize(impl_->persistentStream);
        impl_->persistentActive = false;
    }

    if (impl_->batchStream != nullptr)
    {
        cudaStreamSynchronize(impl_->batchStream);
        cudaStreamDestroy(impl_->batchStream);
        impl_->batchStream = nullptr;
    }
    if (impl_->persistentStream != nullptr)
    {
        cudaStreamDestroy(impl_->persistentStream);
        impl_->persistentStream = nullptr;
    }

    impl_->free_network();

    free_device(impl_->d_mlpReqs);
    free_host_pinned(impl_->h_mlpReqs);
    free_device(impl_->d_fullReqs);
    free_host_pinned(impl_->h_fullReqs);
    free_device(impl_->d_parentAcc);
    free_host_pinned(impl_->h_parentAcc);
    free_device(impl_->d_deltaReqs);
    free_host_pinned(impl_->h_deltaReqs);
    free_device(impl_->d_outValues);
    free_host_pinned(impl_->h_outValues);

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
    if (impl_ == nullptr || !impl_->initialized)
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

    const bool ok =
      alloc_device(impl_->d_ftBiases, ftBiasesCount, "alloc ftBiases", errorOut)
      && alloc_device(impl_->d_psqWeights, psqWeightsCount, "alloc psqWeights", errorOut)
      && alloc_device(impl_->d_threatAndPpWeights, threatAndPpWeightsCount,
                      "alloc threatAndPpWeights", errorOut)
      && alloc_device(impl_->d_fc0Biases, fc0B.size(), "alloc fc0Biases", errorOut)
      && alloc_device(impl_->d_fc0WeightsPacked, fc0W.size(), "alloc fc0Weights", errorOut)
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
                            * sizeof(int32_t);
    impl_->networkLoaded = true;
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

    if (!impl_->ensure_pair(impl_->d_mlpReqs, impl_->h_mlpReqs, impl_->mlpCap, count,
                            "alloc mlpReqs", errorOut)
        || !impl_->ensure_out_cap(count, errorOut))
        return false;

    std::memcpy(impl_->h_mlpReqs, requests, std::size_t(count) * sizeof(GpuMlpRequest));
    if (!check_cuda(cudaMemcpyAsync(impl_->d_mlpReqs, impl_->h_mlpReqs,
                                    std::size_t(count) * sizeof(GpuMlpRequest),
                                    cudaMemcpyHostToDevice, impl_->batchStream),
                    "H2D mlpReqs", errorOut))
        return false;

    const int blocks = (count + MLP_WARPS_PER_BLOCK - 1) / MLP_WARPS_PER_BLOCK;
    nnue_mlp_warp_kernel<<<blocks, MLP_WARPS_PER_BLOCK * 32, 0, impl_->batchStream>>>(
      impl_->network_view(), impl_->d_mlpReqs, count, impl_->d_outValues);
    if (!check_cuda(cudaGetLastError(), "nnue_mlp_warp_kernel launch", errorOut))
        return false;

    if (!check_cuda(cudaMemcpyAsync(impl_->h_outValues, impl_->d_outValues,
                                    std::size_t(count) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    impl_->batchStream),
                    "D2H mlp outValues", errorOut)
        || !check_cuda(cudaStreamSynchronize(impl_->batchStream), "sync mlp", errorOut))
        return false;

    std::memcpy(outValues, impl_->h_outValues, std::size_t(count) * sizeof(int32_t));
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

    if (!impl_->ensure_pair(impl_->d_fullReqs, impl_->h_fullReqs, impl_->fullCap, count,
                            "alloc fullReqs", errorOut)
        || !impl_->ensure_out_cap(count, errorOut))
        return false;

    std::memcpy(impl_->h_fullReqs, requests, std::size_t(count) * sizeof(GpuFullRequest));
    if (!check_cuda(cudaMemcpyAsync(impl_->d_fullReqs, impl_->h_fullReqs,
                                    std::size_t(count) * sizeof(GpuFullRequest),
                                    cudaMemcpyHostToDevice, impl_->batchStream),
                    "H2D fullReqs", errorOut))
        return false;

    nnue_full_eval_kernel<<<count, BLOCK_THREADS, 0, impl_->batchStream>>>(
      impl_->network_view(), impl_->d_fullReqs, count, impl_->d_outValues);
    if (!check_cuda(cudaGetLastError(), "nnue_full_eval_kernel launch", errorOut))
        return false;

    if (!check_cuda(cudaMemcpyAsync(impl_->h_outValues, impl_->d_outValues,
                                    std::size_t(count) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    impl_->batchStream),
                    "D2H full outValues", errorOut)
        || !check_cuda(cudaStreamSynchronize(impl_->batchStream), "sync full", errorOut))
        return false;

    std::memcpy(outValues, impl_->h_outValues, std::size_t(count) * sizeof(int32_t));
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

    if (!impl_->ensure_pair(impl_->d_deltaReqs, impl_->h_deltaReqs, impl_->deltaCap, count,
                            "alloc deltaReqs", errorOut)
        || !impl_->ensure_out_cap(count, errorOut))
        return false;

    std::memcpy(impl_->h_parentAcc, parentAcc, 2 * L1 * sizeof(int16_t));
    std::memcpy(impl_->h_deltaReqs, children, std::size_t(count) * sizeof(GpuDeltaChild));

    if (!check_cuda(cudaMemcpyAsync(impl_->d_parentAcc, impl_->h_parentAcc,
                                    2 * L1 * sizeof(int16_t), cudaMemcpyHostToDevice,
                                    impl_->batchStream),
                    "H2D parentAcc", errorOut)
        || !check_cuda(cudaMemcpyAsync(impl_->d_deltaReqs, impl_->h_deltaReqs,
                                       std::size_t(count) * sizeof(GpuDeltaChild),
                                       cudaMemcpyHostToDevice, impl_->batchStream),
                       "H2D deltaReqs", errorOut))
        return false;

    nnue_delta_batch_kernel<<<count, BLOCK_THREADS, 0, impl_->batchStream>>>(
      impl_->network_view(), impl_->d_parentAcc, impl_->d_deltaReqs, count, impl_->d_outValues);
    if (!check_cuda(cudaGetLastError(), "nnue_delta_batch_kernel launch", errorOut))
        return false;

    if (!check_cuda(cudaMemcpyAsync(impl_->h_outValues, impl_->d_outValues,
                                    std::size_t(count) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    impl_->batchStream),
                    "D2H delta outValues", errorOut)
        || !check_cuda(cudaStreamSynchronize(impl_->batchStream), "sync delta", errorOut))
        return false;

    std::memcpy(outValues, impl_->h_outValues, std::size_t(count) * sizeof(int32_t));
    return true;
}

GpuPersistentSlot* CudaNnueBackend::persistent_slots() {
    return impl_ != nullptr ? impl_->h_slots : nullptr;
}

int CudaNnueBackend::persistent_slot_count() const {
    return impl_ != nullptr && impl_->initialized ? PERSISTENT_SLOT_COUNT : 0;
}

bool CudaNnueBackend::launch_persistent_slice(int maxSliceMs, std::string& errorOut) {
    if (impl_ == nullptr || !impl_->ensure_ready_device(errorOut))
    {
        if (impl_ == nullptr)
            errorOut = "CUDA NNUE backend is not ready.";
        return false;
    }

    const int clampedMs = std::clamp(maxSliceMs, 1, MAX_PERSISTENT_SLICE_MS);
    const int clockKHz  = impl_->info.clockRateKHz > 0 ? impl_->info.clockRateKHz : 1500000;
    const uint64_t maxCycles = static_cast<uint64_t>(clampedMs) * static_cast<uint64_t>(clockKHz);

    *impl_->h_stopFlag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const int gridBlocks = std::clamp(impl_->info.smCount, 1, PERSISTENT_SLOT_COUNT);
    nnue_persistent_worker_kernel<<<gridBlocks, BLOCK_THREADS, 0, impl_->persistentStream>>>(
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
    return impl_ != nullptr && impl_->initialized && impl_->networkLoaded;
}

}  // namespace Stockfish::GPU
