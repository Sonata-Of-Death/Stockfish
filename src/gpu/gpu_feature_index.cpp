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

#include "gpu_feature_index.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <type_traits>

#include "../attacks.h"
#include "../bitboard.h"
#include "../nnue/features/full_threats.h"
#include "../nnue/features/k32h3.h"
#include "../nnue/features/pp_3wide.h"
#include "../position.h"

namespace Stockfish::GPU {

namespace {

using Eval::NNUE::IndexType;
using Eval::NNUE::OrientTBL;
using Eval::NNUE::Features::FullThreats;
using Eval::NNUE::Features::K32H3;
using Eval::NNUE::Features::numValidTargets;
using Eval::NNUE::Features::PP_3Wide;

static_assert(std::is_same_v<PsqIndexList, K32H3::IndexList>);
static_assert(std::is_same_v<ThreatIndexList, ValueList<u16, FullThreats::MaxActiveDimensions>>);

struct alignas(64) ThreatLUTs {
    // [attacker][attacked][from < to]
    std::array<std::array<std::array<u32, 2>, PIECE_NB>, PIECE_NB> lut1{};
    // [pt][from][to]
    std::array<std::array<std::array<u16, SQUARE_NB>, SQUARE_NB>, PIECE_TYPE_NB> lut2{};
};

constexpr std::array<Piece, 12> AllPieces = {
  W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
  B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
};

constexpr ThreatLUTs init_threat_luts() {
    ThreatLUTs                     tables{};
    std::array<u16, PIECE_TYPE_NB> offsets{};

    for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING})
    {
        u16 offset = 0;
        for (Square from = SQ_A1; from <= SQ_H8; ++from)
        {
            const Bitboard below = Attacks::attacks_bb(pt, from, BLACK);
            const Bitboard above = Attacks::attacks_bb(pt, from, WHITE);
            auto&          row   = tables.lut2[pt][from];

            for (Square to = SQ_A1; to <= SQ_H8; ++to)
                row[to] =
                  offset + constexpr_popcount(((1ULL << to) - 1) & (to < from ? below : above));

            if (pt != PAWN || (from >= SQ_A2 && from <= SQ_H7))
                offset += constexpr_popcount(above);
        }
        offsets[pt] = offset;
    }

    IndexType cumulativeOffset = 0;
    for (Piece attacker : AllPieces)
    {
        const PieceType attackerType          = type_of(attacker);
        const IndexType cumulativePieceOffset = offsets[attackerType];
        const IndexType validTargets          = numValidTargets[attacker];

        for (Piece attacked : AllPieces)
        {
            const bool      enemy         = (attacker ^ attacked) == 8;
            const PieceType attackedType  = type_of(attacked);
            const int       targetMap     = FullThreats::map[attackerType - 1][attackedType - 1];
            const bool      semiExcluded  = attackerType == attackedType && (enemy || attackerType != PAWN);
            const IndexType feature =
              cumulativeOffset
              + (color_of(attacked) * (validTargets / 2) + targetMap) * cumulativePieceOffset;

            const bool excluded                = targetMap < 0;
            tables.lut1[attacker][attacked][0] = excluded ? FullThreats::Dimensions : feature;
            tables.lut1[attacker][attacked][1] =
              excluded || semiExcluded ? FullThreats::Dimensions : feature;
        }
        cumulativeOffset += validTargets * cumulativePieceOffset;
    }
    return tables;
}

constexpr ThreatLUTs threat_luts = init_threat_luts();

constexpr IndexType make_pawn_id(Color color, Square square) {
    return 48 * int(color) + square - SQ_A2;
}

constexpr IndexType pp_idx(IndexType a, IndexType b) {
    const IndexType hi = std::max(a, b);
    const IndexType lo = std::min(a, b);
    return hi * (hi - 1) / 2 + lo + PP_3Wide::IndexBase;
}

void append_pawn_pairs(Color            perspective,
                       Square           ksq,
                       Bitboard         updated,
                       Bitboard         pawnsW,
                       Bitboard         pawnsB,
                       ThreatIndexList& out) {
    if (!updated)
        return;

    const u8       orientation = u8(OrientTBL[ksq] ^ (56 * perspective));
    const Bitboard unchanged   = (pawnsW | pawnsB) & ~updated;

    for (Bitboard u = updated; u;)
    {
        const Square   a        = pop_lsb(u);
        const Bitboard partners = pawn_pair_bb(a) & (unchanged | u);
        if (!partners)
            continue;

        const Color     aCol = (pawnsB & a) ? BLACK : WHITE;
        const IndexType aId =
          make_pawn_id(Color(aCol ^ perspective), Square(u8(a) ^ orientation));

        auto push_group = [&](Bitboard group, Color pairedColor) {
            while (group)
            {
                const Square    to  = pop_lsb(group);
                const IndexType bId =
                  make_pawn_id(Color(pairedColor ^ perspective), Square(u8(to) ^ orientation));
                out.push_back(u16(pp_idx(aId, bId)));
            }
        };

        push_group(pawnsB & partners, BLACK);
        push_group(pawnsW & partners, WHITE);
    }
}

void append_pawn_threats(Color            perspective,
                         const Position&  pos,
                         Square           ksq,
                         Color            attackerColor,
                         Direction        attkDir,
                         ThreatIndexList& active) {
    const Bitboard targets = pos.pieces(KNIGHT, ROOK);
    Bitboard       attacks = shift(pos.pieces(attackerColor, PAWN), attkDir) & targets;
    while (attacks)
    {
        const Square to       = pop_lsb(attacks);
        const Square from     = to - attkDir;
        const Piece  attacked = pos.piece_on(to);
        const Piece  attacker = make_piece(attackerColor, PAWN);
        const auto   index    = make_threat_index(perspective, attacker, from, to, attacked, ksq);
        active.push_back_if_lt(u16(index), u16(FullThreats::Dimensions));
    }
}

}  // namespace

void copy_threat_luts(u32 outLut1[PIECE_NB][PIECE_NB][2],
                      u16 outLut2[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB]) {
    for (int a = 0; a < PIECE_NB; ++a)
        for (int b = 0; b < PIECE_NB; ++b)
            for (int dir = 0; dir < 2; ++dir)
                outLut1[a][b][dir] = threat_luts.lut1[a][b][dir];

    for (int pt = 0; pt < PIECE_TYPE_NB; ++pt)
        for (int from = 0; from < SQUARE_NB; ++from)
            for (int to = 0; to < SQUARE_NB; ++to)
                outLut2[pt][from][to] = threat_luts.lut2[pt][from][to];
}

IndexType make_threat_index(
  Color perspective, Piece attacker, Square from, Square to, Piece attacked, Square ksq) {
    const u8       orientation      = u8(OrientTBL[ksq] ^ (56 * perspective));
    const unsigned fromOriented     = u8(from) ^ orientation;
    const unsigned toOriented       = u8(to) ^ orientation;
    const u8       swap             = u8(8 * perspective);
    const unsigned attackerOriented = attacker ^ swap;
    const unsigned attackedOriented = attacked ^ swap;

    return threat_luts.lut1[attackerOriented][attackedOriented][fromOriented < toOriented]
         + threat_luts.lut2[type_of(attacker)][fromOriented][toOriented];
}

IndexType make_pair_index(
  Color perspective, Color color, Square from, Square to, Color pairedColor, Square ksq) {
    const u8       orientation  = u8(OrientTBL[ksq] ^ (56 * perspective));
    const unsigned fromOriented = u8(from) ^ orientation;
    const unsigned toOriented   = u8(to) ^ orientation;

    assert(fromOriented >= SQ_A2 && fromOriented <= SQ_H7);
    assert(toOriented >= SQ_A2 && toOriented <= SQ_H7);

    const IndexType idA = make_pawn_id(Color(color ^ perspective), Square(fromOriented));
    const IndexType idB = make_pawn_id(Color(pairedColor ^ perspective), Square(toOriented));
    return pp_idx(idA, idB);
}

void append_changed_psq_indices(Color             perspective,
                                Square            ksq,
                                const DirtyPiece& diff,
                                PsqIndexList&     removed,
                                PsqIndexList&     added) {
    removed.push_back(u16(K32H3::make_index(perspective, diff.from, diff.pc, ksq)));
    if (diff.to != SQ_NONE)
        added.push_back(u16(K32H3::make_index(perspective, diff.to, diff.pc, ksq)));
    if (diff.remove_sq != SQ_NONE)
        removed.push_back(u16(K32H3::make_index(perspective, diff.remove_sq, diff.remove_pc, ksq)));
    if (diff.add_sq != SQ_NONE)
        added.push_back(u16(K32H3::make_index(perspective, diff.add_sq, diff.add_pc, ksq)));
}

void append_active_threat_indices(Color perspective, const Position& pos, ThreatIndexList& active) {
    const Square   ksq                = pos.square<KING>(perspective);
    const Bitboard occupied           = pos.pieces();
    const Bitboard minorSliderTargets = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK);
    const Bitboard queenTargets       = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK, QUEEN);

    append_pawn_threats(perspective, pos, ksq, WHITE, NORTH_EAST, active);
    append_pawn_threats(perspective, pos, ksq, WHITE, NORTH_WEST, active);
    append_pawn_threats(perspective, pos, ksq, BLACK, SOUTH_WEST, active);
    append_pawn_threats(perspective, pos, ksq, BLACK, SOUTH_EAST, active);

    for (Color c : {WHITE, BLACK})
    {
        for (PieceType pt = KNIGHT; pt < KING; ++pt)
        {
            const Piece    attacker = make_piece(c, pt);
            const Bitboard targets  = pt == KNIGHT || pt == QUEEN ? queenTargets : minorSliderTargets;
            for (Bitboard bb = pos.pieces(c, pt); bb;)
            {
                const Square from = pop_lsb(bb);
                for (Bitboard attacks = Attacks::attacks_bb(pt, from, occupied) & targets; attacks;)
                {
                    const Square to       = pop_lsb(attacks);
                    const Piece  attacked = pos.piece_on(to);
                    const auto   index =
                      make_threat_index(perspective, attacker, from, to, attacked, ksq);
                    active.push_back_if_lt(u16(index), u16(FullThreats::Dimensions));
                }
            }
        }
    }
}

void append_changed_threat_indices(Color               perspective,
                                   Square              ksq,
                                   const DirtyThreats& diff,
                                   ThreatIndexList&    removed,
                                   ThreatIndexList&    added) {
    for (const auto& dirty : diff.list)
    {
        const auto index = make_threat_index(perspective, dirty.pc(), dirty.pc_sq(),
                                             dirty.threatened_sq(), dirty.threatened_pc(), ksq);
        if (dirty.add())
            added.push_back_if_lt(u16(index), u16(FullThreats::Dimensions));
        else
            removed.push_back_if_lt(u16(index), u16(FullThreats::Dimensions));
    }
}

void append_active_pair_indices(Color perspective, const Position& pos, ThreatIndexList& active) {
    const Bitboard white = pos.pieces(WHITE, PAWN);
    const Bitboard black = pos.pieces(BLACK, PAWN);
    append_pawn_pairs(perspective, pos.square<KING>(perspective), white | black, white, black,
                      active);
}

void append_changed_pair_indices(Color                 perspective,
                                 Square                ksq,
                                 const DirtyPawnPairs& diff,
                                 ThreatIndexList&      removed,
                                 ThreatIndexList&      added) {
    const auto& before = diff.before;
    const auto& after  = diff.after;

    if (before[WHITE] == after[WHITE] && before[BLACK] == after[BLACK])
        return;

    append_pawn_pairs(perspective, ksq, (after[WHITE] & ~before[WHITE]) | (after[BLACK] & ~before[BLACK]),
                      after[WHITE], after[BLACK], added);
    append_pawn_pairs(perspective, ksq, (before[WHITE] & ~after[WHITE]) | (before[BLACK] & ~after[BLACK]),
                      before[WHITE], before[BLACK], removed);
}

}  // namespace Stockfish::GPU
