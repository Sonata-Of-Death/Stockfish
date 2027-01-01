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

#ifndef GPU_FEATURE_INDEX_H_INCLUDED
#define GPU_FEATURE_INDEX_H_INCLUDED

#include "../misc.h"
#include "../nnue/nnue_common.h"
#include "../types.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::GPU {

using PsqIndexList    = ValueList<u16, 32>;
using ThreatIndexList = ValueList<u16, 256>;

void copy_threat_luts(u32 outLut1[PIECE_NB][PIECE_NB][2],
                      u16 outLut2[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB]);

Eval::NNUE::IndexType make_threat_index(
  Color perspective, Piece attacker, Square from, Square to, Piece attacked, Square ksq);

Eval::NNUE::IndexType make_pair_index(
  Color perspective, Color color, Square from, Square to, Color pairedColor, Square ksq);

void append_changed_psq_indices(Color             perspective,
                                Square            ksq,
                                const DirtyPiece& diff,
                                PsqIndexList&     removed,
                                PsqIndexList&     added);

void append_active_threat_indices(Color perspective, const Position& pos, ThreatIndexList& active);

void append_changed_threat_indices(Color               perspective,
                                   Square              ksq,
                                   const DirtyThreats& diff,
                                   ThreatIndexList&    removed,
                                   ThreatIndexList&    added);

void append_active_pair_indices(Color perspective, const Position& pos, ThreatIndexList& active);

void append_changed_pair_indices(Color                 perspective,
                                 Square                ksq,
                                 const DirtyPawnPairs& diff,
                                 ThreatIndexList&      removed,
                                 ThreatIndexList&      added);

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_FEATURE_INDEX_H_INCLUDED
