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

#ifndef GPU_EVAL_CACHE_H_INCLUDED
#define GPU_EVAL_CACHE_H_INCLUDED

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "../types.h"

namespace Stockfish::GPU {

// Lock-free thread-safe direct-mapped Zobrist evaluation cache storing raw NNUE scores.
// Layout per 64-bit entry: bits [16..63] = 48-bit key tag (key >> 16),
// bits [0..15] = biased rawNnue (rawNnue + 32768). Entry == 0 means empty.
class GpuSharedEvalCache {
   public:
    static constexpr std::size_t Size = 131072;  // 131072 * 8B = 1 MiB
    static constexpr std::size_t Mask = Size - 1;

    GpuSharedEvalCache() { clear(); }

    bool probe(Key key, Value& outRawNnue) const {
        const uint64_t tag = key >> 16;
        if (tag == 0)
            return false;

        const uint64_t packed =
          entries_[static_cast<std::size_t>(key) & Mask].load(std::memory_order_relaxed);
        if (packed == 0 || (packed >> 16) != tag)
            return false;

        outRawNnue = static_cast<Value>(static_cast<int32_t>(packed & 0xFFFFULL) - 32768);
        return true;
    }

    void store(Key key, Value rawNnue) {
        const uint64_t tag = key >> 16;
        if (tag == 0 || rawNnue < -32768 || rawNnue > 32767)
            return;

        const uint64_t biased = static_cast<uint16_t>(static_cast<int32_t>(rawNnue) + 32768);
        const uint64_t packed = (key & ~0xFFFFULL) | biased;
        entries_[static_cast<std::size_t>(key) & Mask].store(packed, std::memory_order_relaxed);
    }

    void clear() {
        for (auto& e : entries_)
            e.store(0, std::memory_order_relaxed);
    }

   private:
    std::array<std::atomic<uint64_t>, Size> entries_{};
};

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_EVAL_CACHE_H_INCLUDED
