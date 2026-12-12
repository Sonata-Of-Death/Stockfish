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
#include <cstddef>

#include "../types.h"

namespace Stockfish::GPU {

// Per-worker direct-mapped Zobrist evaluation cache storing raw NNUE scores.
class GpuEvalCache {
   public:
    static constexpr std::size_t Size = 4096;
    static constexpr std::size_t Mask = Size - 1;

    struct Entry {
        Key   key     = 0;
        Value rawNnue = 0;
        bool  valid   = false;
    };

    bool probe(Key key, Value& outRawNnue) const {
        const Entry& e = entries_[static_cast<std::size_t>(key) & Mask];
        if (e.valid && e.key == key)
        {
            outRawNnue = e.rawNnue;
            return true;
        }
        return false;
    }

    void store(Key key, Value rawNnue) {
        Entry& e  = entries_[static_cast<std::size_t>(key) & Mask];
        e.key     = key;
        e.rawNnue = rawNnue;
        e.valid   = true;
    }

    void clear() { entries_.fill(Entry{}); }

   private:
    std::array<Entry, Size> entries_{};
};

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_EVAL_CACHE_H_INCLUDED
