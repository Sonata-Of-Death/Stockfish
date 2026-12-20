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

#ifndef GPU_CUDA_COMMON_H_INCLUDED
#define GPU_CUDA_COMMON_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <string>

namespace Stockfish::GPU {

inline constexpr int L1                   = 1024;
inline constexpr int L2                   = 32;
inline constexpr int L3                   = 32;
inline constexpr int MAX_LAYER_STACKS     = 192;
inline constexpr int PSQ_BLOCK_DIM        = 22528;
inline constexpr int PSQ_DIMS             = 67584;
inline constexpr int THREAT_PP_DIMS       = 64368;
inline constexpr int MAX_PSQ_ACTIVE       = 32;
inline constexpr int MAX_THREAT_PP_ACTIVE = 256;
inline constexpr int MAX_DELTA_PSQ        = 4;
inline constexpr int MAX_DELTA_THREAT     = 256;

inline constexpr int PERSISTENT_SLOT_COUNT   = 64;
inline constexpr int MAX_PERSISTENT_SLICE_MS = 150;
inline constexpr int CUDA_STREAM_POOL_SIZE   = 16;

enum class GpuMode : int {
    Cpu        = 0,
    Hybrid     = 1,
    Persistent = 2,
    Batch      = 3
};

struct GpuDeviceInfo {
    int         deviceId       = -1;
    std::string name;
    int         computeMajor   = 0;
    int         computeMinor   = 0;
    int         smCount        = 0;
    int         clockRateKHz   = 0;
    std::size_t totalGlobalMem = 0;
    std::size_t freeGlobalMem  = 0;
    bool        supportsDp4a   = false;
    bool        supportsWmma   = false;
};

struct alignas(32) GpuMlpRequest {
    uint8_t transformed[L1];
    int32_t bucket;
    int32_t pad[7];
};

struct alignas(16) GpuFullRequest {
    uint32_t psqFeatures[2][MAX_PSQ_ACTIVE];
    uint16_t threatFeatures[2][MAX_THREAT_PP_ACTIVE];
    uint8_t  psqCount[2];
    uint16_t threatCount[2];
    int32_t  bucket;
};

struct alignas(16) GpuDeltaChild {
    uint32_t psqRem[2][MAX_DELTA_PSQ];
    uint32_t psqAdd[2][MAX_DELTA_PSQ];
    uint16_t threatRem[2][MAX_DELTA_THREAT];
    uint16_t threatAdd[2][MAX_DELTA_THREAT];
    uint8_t  psqRemCount[2];
    uint8_t  psqAddCount[2];
    uint16_t threatRemCount[2];
    uint16_t threatAddCount[2];
    uint8_t  stm;
    int32_t  bucket;
};

struct alignas(16) GpuCompactPosition {
    uint8_t  board[64];
    uint8_t  ksq[2];
    uint8_t  stm;
    uint8_t  rule50;
    int16_t  bucket;
    int16_t  material;
    uint64_t reserved;
};

static_assert(sizeof(GpuCompactPosition) == 80, "GpuCompactPosition must be 80 bytes");

enum PersistentSlotState : uint32_t {
    SLOT_EMPTY = 0,
    SLOT_READY = 1,
    SLOT_BUSY  = 2,
    SLOT_DONE  = 3
};

enum PersistentSlotKind : uint32_t {
    SLOT_KIND_MLP  = 0,
    SLOT_KIND_FULL = 1
};

struct alignas(64) GpuPersistentSlot {
    volatile uint32_t state;
    uint32_t          kind;
    volatile int32_t  result;
    uint32_t          reserved;
    union {
        GpuMlpRequest  mlp;
        GpuFullRequest full;
    };
};

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_CUDA_COMMON_H_INCLUDED
