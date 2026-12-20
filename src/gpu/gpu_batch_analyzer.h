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

#ifndef GPU_BATCH_ANALYZER_H_INCLUDED
#define GPU_BATCH_ANALYZER_H_INCLUDED

#include <cstdint>
#include <string>

namespace Stockfish::Eval::NNUE {
class Network;
}

namespace Stockfish::GPU {

class GpuEvaluator;

struct BatchAnalyzeOptions {
    std::string mode        = "gpu";   // "gpu", "cpu", "cpu-fresh"
    std::string gamesFile;             // .txt (UCI), .pgn (SAN), or .epd
    std::string level       = "ply1";  // "ply0" or "ply1"
    int         threads     = 16;
    int         batchSize   = 8192;
    std::string outJsonPath;           // .json (summary), .jsonl, or .csv
};

struct BatchAnalyzeResult {
    bool        ok              = false;
    std::string error;
    std::string requestedMode;
    std::string actualMode;
    bool        fallbackToCpu   = false;
    std::string level;
    int         threads         = 0;
    int         batchSize       = 0;
    uint64_t    games           = 0;
    uint64_t    totalPlies      = 0;
    uint64_t    evaluatedPlies  = 0;
    uint64_t    totalEvals      = 0;
    uint64_t    inCheckChildren = 0;
    uint64_t    gpuEvals        = 0;
    uint64_t    gpuBatches      = 0;
    uint64_t    blunders        = 0;
    uint64_t    mistakes        = 0;
    uint64_t    inaccuracies    = 0;
    uint64_t    totalCpl        = 0;
    double      avgCpl          = 0.0;
    double      elapsedMs       = 0.0;
    double      mevalsPerSec    = 0.0;
    uint64_t    checksum        = 0;
};

BatchAnalyzeResult run_batch_analyze(const BatchAnalyzeOptions& options,
                                     const Eval::NNUE::Network& net,
                                     GpuEvaluator*              gpuEvaluator);

std::string format_batch_analyze_summary(const BatchAnalyzeResult& result);

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_BATCH_ANALYZER_H_INCLUDED
