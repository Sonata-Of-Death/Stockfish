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

#include "gpu_batch_analyzer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../evaluate.h"
#include "../movegen.h"
#include "../nnue/network.h"
#include "../nnue/nnue_accumulator.h"
#include "../position.h"
#include "../types.h"
#include "cuda_common.h"

#ifdef USE_CUDA
    #include "gpu_evaluator.h"
#endif

namespace Stockfish::GPU {

namespace {

constexpr const char* StartFenStr =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr std::size_t MaxAccStackSafeDepth = Eval::NNUE::AccumulatorStack::MaxSize - 12;

struct GameRecord {
    std::string              id;
    std::vector<std::string> moves;
};

struct WorkerStats {
    uint64_t    totalPlies      = 0;
    uint64_t    evaluatedPlies  = 0;
    uint64_t    totalEvals      = 0;
    uint64_t    inCheckChildren = 0;
    uint64_t    blunders        = 0;
    uint64_t    mistakes        = 0;
    uint64_t    inaccuracies    = 0;
    uint64_t    totalCpl        = 0;
    uint64_t    checksum        = 0;
    bool        hadError        = false;
    std::string error;

    void merge_from(const WorkerStats& other) {
        totalPlies += other.totalPlies;
        evaluatedPlies += other.evaluatedPlies;
        totalEvals += other.totalEvals;
        inCheckChildren += other.inCheckChildren;
        blunders += other.blunders;
        mistakes += other.mistakes;
        inaccuracies += other.inaccuracies;
        totalCpl += other.totalCpl;
        checksum += other.checksum;
        if (other.hadError && !hadError)
        {
            hadError = true;
            error    = other.error;
        }
    }
};

std::string to_lower_ascii(std::string s) {
    for (char& ch : s)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t hash_ply0(uint64_t gameIdx, int ply, int32_t score) {
    uint64_t h = splitmix64((gameIdx << 20) ^ static_cast<uint64_t>(ply));
    return splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(score)));
}

uint64_t hash_ply1(uint64_t gameIdx, int ply, int32_t bestScore, int32_t playedScore) {
    uint64_t h = splitmix64((gameIdx << 20) ^ static_cast<uint64_t>(ply));
    h          = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(bestScore)));
    return splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(playedScore)));
}

int32_t static_material_eval(const Position& pos) {
    const Color   stm    = pos.side_to_move();
    const int32_t ourMat = 521 * pos.count<PAWN>(stm) + pos.non_pawn_material(stm);
    const int32_t oppMat = 521 * pos.count<PAWN>(~stm) + pos.non_pawn_material(~stm);
    return std::clamp(ourMat - oppMat, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

Move find_uci_move(const Position& pos, std::string_view sv, const MoveList<ALL>& moves) {
    if (sv.size() < 4 || sv.size() > 5)
        return Move::none();

    const int fromFile = sv[0] - 'a';
    const int fromRank = sv[1] - '1';
    const int toFile   = sv[2] - 'a';
    const int toRank   = sv[3] - '1';
    if (fromFile < 0 || fromFile > 7 || fromRank < 0 || fromRank > 7 || toFile < 0 || toFile > 7
        || toRank < 0 || toRank > 7)
        return Move::none();

    const Square from = make_square(File(fromFile), Rank(fromRank));
    const Square to   = make_square(File(toFile), Rank(toRank));
    const char   prom = (sv.size() == 5)
                        ? static_cast<char>(std::tolower(static_cast<unsigned char>(sv[4])))
                        : '\0';

    for (const Move m : moves)
    {
        if (m.from_sq() != from)
            continue;
        const Square mTo = (m.type_of() == CASTLING && !pos.is_chess960())
                           ? make_square(m.to_sq() > from ? FILE_G : FILE_C, rank_of(from))
                           : m.to_sq();
        if (mTo != to)
            continue;
        if (m.type_of() == PROMOTION)
        {
            if (sv.size() == 5 && prom == " pnbrqk"[m.promotion_type()])
                return m;
        }
        else if (sv.size() == 4)
        {
            return m;
        }
    }
    return Move::none();
}

void record_ply1_scores(WorkerStats& stats,
                        uint64_t     gameIdx,
                        int          ply,
                        int32_t      bestScore,
                        int32_t      playedScore) {
    const int32_t cpl = std::max<int32_t>(0, bestScore - playedScore);
    stats.totalCpl += static_cast<uint64_t>(cpl);
    if (cpl >= 200)
        ++stats.blunders;
    else if (cpl >= 100)
        ++stats.mistakes;
    else if (cpl >= 50)
        ++stats.inaccuracies;
    ++stats.evaluatedPlies;
    stats.checksum += hash_ply1(gameIdx, ply, bestScore, playedScore);
}

bool load_games_file(const std::string&       path,
                     std::vector<GameRecord>& outGames,
                     std::string&             errorOut) {
    std::ifstream in(path);
    if (!in)
    {
        errorOut = "Failed to open games file: " + path;
        return false;
    }

    std::string line;
    std::size_t lineIdx = 0;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;

        GameRecord        rec;
        const std::size_t tabPos = line.find('\t');
        std::string_view  movesView;
        if (tabPos != std::string::npos)
        {
            rec.id    = line.substr(0, tabPos);
            movesView = std::string_view(line).substr(tabPos + 1);
        }
        else
        {
            rec.id    = "game_" + std::to_string(lineIdx);
            movesView = line;
        }

        std::size_t pos = 0;
        while (pos < movesView.size())
        {
            while (pos < movesView.size() && std::isspace(static_cast<unsigned char>(movesView[pos])))
                ++pos;
            if (pos >= movesView.size())
                break;
            std::size_t end = pos;
            while (end < movesView.size() && !std::isspace(static_cast<unsigned char>(movesView[end])))
                ++end;
            rec.moves.emplace_back(movesView.substr(pos, end - pos));
            pos = end;
        }
        outGames.push_back(std::move(rec));
        ++lineIdx;
    }

    if (outGames.empty())
    {
        errorOut = "No games found in file: " + path;
        return false;
    }
    return true;
}

Value eval_cpu_position(const Eval::NNUE::Network&     net,
                        const Position&                pos,
                        Eval::NNUE::AccumulatorStack&  accStack,
                        Eval::NNUE::AccumulatorCaches& caches,
                        bool                           fresh) {
    if (!fresh)
        return Eval::evaluate(net, pos, accStack, caches);

    auto freshStack = std::make_unique<Eval::NNUE::AccumulatorStack>();
    freshStack->reset();
    return Eval::evaluate(net, pos, *freshStack, caches);
}

int32_t eval_in_check_child_cpu(const Eval::NNUE::Network&     net,
                                Position&                      childPos,
                                Eval::NNUE::AccumulatorStack&  accStack,
                                Eval::NNUE::AccumulatorCaches& caches,
                                bool                           fresh,
                                WorkerStats&                   stats) {
    const MoveList<ALL> evasions(childPos);
    if (evasions.size() == 0)
        return VALUE_MATE - 1;

    int32_t minUs = VALUE_INFINITE;
    for (const Move e : evasions)
    {
        Dirties& d = accStack.push(childPos);
        childPos.do_move(e, childPos.gives_check(e), d);

        int32_t usScore = 0;
        if (!childPos.checkers())
        {
            usScore = eval_cpu_position(net, childPos, accStack, caches, fresh);
            ++stats.totalEvals;
        }
        else if (MoveList<ALL>(childPos).size() == 0)
        {
            usScore = -(VALUE_MATE - 2);
        }
        else
        {
            usScore = static_material_eval(childPos);
        }

        minUs = std::min(minUs, usScore);
        accStack.pop();
        childPos.undo_move(e);
    }
    return minUs;
}

void run_cpu_game_ply0(uint64_t                       gameIdx,
                       const GameRecord&              game,
                       const Eval::NNUE::Network&     net,
                       Position&                      pos,
                       Eval::NNUE::AccumulatorStack&  accStack,
                       Eval::NNUE::AccumulatorCaches& caches,
                       bool                           fresh,
                       WorkerStats&                   stats) {
    accStack.reset();
    pos.set(StartFenStr, false);
    std::size_t accDepth = 0;

    for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
    {
        const MoveList<ALL> legalMoves(pos);
        const Move          played = find_uci_move(pos, game.moves[ply], legalMoves);
        if (played == Move::none())
            break;

        ++stats.totalPlies;
        if (!pos.checkers())
        {
            const Value v = eval_cpu_position(net, pos, accStack, caches, fresh);
            ++stats.evaluatedPlies;
            ++stats.totalEvals;
            stats.checksum += hash_ply0(gameIdx, static_cast<int>(ply), static_cast<int32_t>(v));
        }

        if (accDepth >= MaxAccStackSafeDepth)
        {
            accStack.reset();
            accDepth = 0;
        }
        Dirties& d = accStack.push(pos);
        pos.do_move(played, pos.gives_check(played), d);
        ++accDepth;
    }
}

void run_cpu_game_ply1(uint64_t                       gameIdx,
                       const GameRecord&              game,
                       const Eval::NNUE::Network&     net,
                       Position&                      pos,
                       Eval::NNUE::AccumulatorStack&  accStack,
                       Eval::NNUE::AccumulatorCaches& caches,
                       bool                           fresh,
                       WorkerStats&                   stats) {
    accStack.reset();
    pos.set(StartFenStr, false);
    std::size_t accDepth = 0;

    for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
    {
        const MoveList<ALL> legalMoves(pos);
        const Move          played = find_uci_move(pos, game.moves[ply], legalMoves);
        if (played == Move::none())
            break;

        ++stats.totalPlies;
        if (legalMoves.size() > 0)
        {
            int32_t bestScore   = -VALUE_INFINITE;
            int32_t playedScore = 0;

            for (const Move m : legalMoves)
            {
                Dirties& d = accStack.push(pos);
                pos.do_move(m, pos.gives_check(m), d);

                int32_t moveScore = 0;
                if (!pos.checkers())
                {
                    moveScore = -eval_cpu_position(net, pos, accStack, caches, fresh);
                    ++stats.totalEvals;
                }
                else
                {
                    ++stats.inCheckChildren;
                    moveScore = eval_in_check_child_cpu(net, pos, accStack, caches, fresh, stats);
                }

                bestScore = std::max(bestScore, moveScore);
                if (m == played)
                    playedScore = moveScore;

                accStack.pop();
                pos.undo_move(m);
            }

            record_ply1_scores(stats, gameIdx, static_cast<int>(ply), bestScore, playedScore);
        }

        if (accDepth >= MaxAccStackSafeDepth)
        {
            accStack.reset();
            accDepth = 0;
        }
        Dirties& d = accStack.push(pos);
        pos.do_move(played, pos.gives_check(played), d);
        ++accDepth;
    }
}

void cpu_worker_loop(const std::vector<GameRecord>& games,
                     std::atomic<std::size_t>&      nextGame,
                     const Eval::NNUE::Network&     net,
                     bool                           isPly1,
                     bool                           fresh,
                     WorkerStats&                   outStats) {
    auto pos      = std::make_unique<Position>();
    auto accStack = std::make_unique<Eval::NNUE::AccumulatorStack>();
    auto caches   = std::make_unique<Eval::NNUE::AccumulatorCaches>(net);

    for (;;)
    {
        const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
        if (gIdx >= games.size())
            break;

        if (isPly1)
            run_cpu_game_ply1(gIdx, games[gIdx], net, *pos, *accStack, *caches, fresh, outStats);
        else
            run_cpu_game_ply0(gIdx, games[gIdx], net, *pos, *accStack, *caches, fresh, outStats);
    }
}

#ifdef USE_CUDA

struct PendingPly {
    uint64_t gameIdx     = 0;
    int      ply         = 0;
    int      remaining   = 0;
    int32_t  bestScore   = -VALUE_INFINITE;
    int32_t  playedScore = 0;
    bool     active      = false;
};

struct PendingEvasion {
    std::size_t plySlot    = 0;
    bool        isPlayed   = false;
    int         remaining  = 0;
    int32_t     minUsScore = VALUE_INFINITE;
    bool        active     = false;
};

struct BatchItem {
    bool        isEvasion  = false;
    std::size_t targetSlot = 0;
    bool        isPlayed   = false;
};

template<typename SlotT>
std::size_t alloc_slot(std::vector<SlotT>& slots, std::vector<std::size_t>& freeList) {
    if (!freeList.empty())
    {
        const std::size_t idx = freeList.back();
        freeList.pop_back();
        slots[idx]        = SlotT{};
        slots[idx].active = true;
        return idx;
    }
    slots.emplace_back();
    slots.back().active = true;
    return slots.size() - 1;
}

template<typename SlotT>
void release_slot(std::vector<SlotT>& slots, std::vector<std::size_t>& freeList, std::size_t idx) {
    slots[idx].active = false;
    freeList.push_back(idx);
}

class GpuPly0Batcher {
   public:
    GpuPly0Batcher(const Eval::NNUE::Network& net,
                   GpuEvaluator&              gpu,
                   int                        batchSize,
                   WorkerStats&               stats) :
        net_(net),
        gpu_(gpu),
        batchSize_(batchSize),
        stats_(stats) {
        positions_.reserve(batchSize);
        metas_.reserve(batchSize);
        outScaled_.resize(batchSize);
    }

    bool push(const Position& pos, uint64_t gameIdx, int ply) {
        GpuCompactPosition cp;
        GpuEvaluator::pack_compact_position(pos, net_, cp);
        positions_.push_back(cp);
        metas_.push_back({gameIdx, ply});
        if (static_cast<int>(positions_.size()) >= batchSize_)
            return flush();
        return true;
    }

    bool flush() {
        if (positions_.empty())
            return true;
        const int cnt = static_cast<int>(positions_.size());
        if (static_cast<int>(outScaled_.size()) < cnt)
            outScaled_.resize(cnt);

        if (!gpu_.evaluate_batch_compact(positions_.data(), cnt, nullptr, outScaled_.data()))
        {
            stats_.hadError = true;
            stats_.error    = "GPU evaluate_batch_compact failed during ply0 analysis.";
            return false;
        }

        for (int i = 0; i < cnt; ++i)
        {
            ++stats_.evaluatedPlies;
            ++stats_.totalEvals;
            stats_.checksum +=
              hash_ply0(metas_[i].gameIdx, metas_[i].ply, static_cast<int32_t>(outScaled_[i]));
        }
        positions_.clear();
        metas_.clear();
        return true;
    }

   private:
    struct Meta {
        uint64_t gameIdx;
        int      ply;
    };
    const Eval::NNUE::Network&      net_;
    GpuEvaluator&                   gpu_;
    int                             batchSize_;
    WorkerStats&                    stats_;
    std::vector<GpuCompactPosition> positions_;
    std::vector<Meta>               metas_;
    std::vector<Value>              outScaled_;
};

class GpuPly1Batcher {
   public:
    GpuPly1Batcher(const Eval::NNUE::Network& net,
                   GpuEvaluator&              gpu,
                   int                        batchSize,
                   WorkerStats&               stats) :
        net_(net),
        gpu_(gpu),
        batchSize_(batchSize),
        stats_(stats) {
        positions_.reserve(batchSize);
        items_.reserve(batchSize);
        outScaled_.resize(batchSize);
    }

    bool process_ply(Position& pos, uint64_t gameIdx, int ply, Move played) {
        const MoveList<ALL> legalMoves(pos);
        if (legalMoves.size() == 0)
            return true;

        const std::size_t plySlot = alloc_slot(plySlots_, freePlySlots_);
        plySlots_[plySlot].gameIdx   = gameIdx;
        plySlots_[plySlot].ply       = ply;
        plySlots_[plySlot].remaining = 1;  // Sentinel while iterating legalMoves

        for (const Move m : legalMoves)
        {
            const bool isPlayed = (m == played);
            pos.do_move(m);

            if (!pos.checkers())
            {
                ++plySlots_[plySlot].remaining;
                GpuCompactPosition cp;
                GpuEvaluator::pack_compact_position(pos, net_, cp);
                positions_.push_back(cp);
                items_.push_back({false, plySlot, isPlayed});
            }
            else
            {
                ++stats_.inCheckChildren;
                if (!handle_in_check_child(pos, plySlot, isPlayed))
                {
                    pos.undo_move(m);
                    return false;
                }
            }

            pos.undo_move(m);

            if (static_cast<int>(positions_.size()) >= batchSize_)
            {
                if (!flush())
                    return false;
            }
        }

        if (--plySlots_[plySlot].remaining == 0)
        {
            const PendingPly& pp = plySlots_[plySlot];
            record_ply1_scores(stats_, pp.gameIdx, pp.ply, pp.bestScore, pp.playedScore);
            release_slot(plySlots_, freePlySlots_, plySlot);
        }
        return true;
    }

    bool flush() {
        if (positions_.empty())
            return true;

        const int cnt = static_cast<int>(positions_.size());
        if (static_cast<int>(outScaled_.size()) < cnt)
            outScaled_.resize(cnt);

        if (!gpu_.evaluate_batch_compact(positions_.data(), cnt, nullptr, outScaled_.data()))
        {
            stats_.hadError = true;
            stats_.error    = "GPU evaluate_batch_compact failed during ply1 analysis.";
            return false;
        }

        for (int i = 0; i < cnt; ++i)
        {
            ++stats_.totalEvals;
            const BatchItem& item = items_[i];
            const int32_t    val  = static_cast<int32_t>(outScaled_[i]);
            if (!item.isEvasion)
            {
                apply_ply_child_score(item.targetSlot, item.isPlayed, -val);
            }
            else
            {
                PendingEvasion& ev = evasionSlots_[item.targetSlot];
                ev.minUsScore      = std::min(ev.minUsScore, val);
                if (--ev.remaining == 0)
                {
                    apply_ply_child_score(ev.plySlot, ev.isPlayed, ev.minUsScore);
                    release_slot(evasionSlots_, freeEvasionSlots_, item.targetSlot);
                }
            }
        }

        positions_.clear();
        items_.clear();
        return true;
    }

   private:
    void apply_ply_child_score(std::size_t plySlot, bool isPlayed, int32_t score) {
        PendingPly& pp = plySlots_[plySlot];
        pp.bestScore   = std::max(pp.bestScore, score);
        if (isPlayed)
            pp.playedScore = score;
        if (--pp.remaining == 0)
        {
            record_ply1_scores(stats_, pp.gameIdx, pp.ply, pp.bestScore, pp.playedScore);
            release_slot(plySlots_, freePlySlots_, plySlot);
        }
    }

    bool handle_in_check_child(Position& childPos, std::size_t plySlot, bool isPlayed) {
        const MoveList<ALL> evasions(childPos);
        if (evasions.size() == 0)
        {
            PendingPly& pp = plySlots_[plySlot];
            pp.bestScore   = std::max(pp.bestScore, static_cast<int32_t>(VALUE_MATE - 1));
            if (isPlayed)
                pp.playedScore = VALUE_MATE - 1;
            return true;
        }

        const std::size_t evSlot = alloc_slot(evasionSlots_, freeEvasionSlots_);
        evasionSlots_[evSlot].plySlot  = plySlot;
        evasionSlots_[evSlot].isPlayed = isPlayed;
        ++plySlots_[plySlot].remaining;

        for (const Move e : evasions)
        {
            childPos.do_move(e);
            if (!childPos.checkers())
            {
                ++evasionSlots_[evSlot].remaining;
                GpuCompactPosition cp;
                GpuEvaluator::pack_compact_position(childPos, net_, cp);
                positions_.push_back(cp);
                items_.push_back({true, evSlot, false});
            }
            else if (MoveList<ALL>(childPos).size() == 0)
            {
                evasionSlots_[evSlot].minUsScore =
                  std::min(evasionSlots_[evSlot].minUsScore, static_cast<int32_t>(-(VALUE_MATE - 2)));
            }
            else
            {
                evasionSlots_[evSlot].minUsScore =
                  std::min(evasionSlots_[evSlot].minUsScore, static_material_eval(childPos));
            }
            childPos.undo_move(e);
        }

        if (evasionSlots_[evSlot].remaining == 0)
        {
            const int32_t minUs = evasionSlots_[evSlot].minUsScore;
            release_slot(evasionSlots_, freeEvasionSlots_, evSlot);
            apply_ply_child_score(plySlot, isPlayed, minUs);
        }
        return true;
    }

    const Eval::NNUE::Network&      net_;
    GpuEvaluator&                   gpu_;
    int                             batchSize_;
    WorkerStats&                    stats_;
    std::vector<GpuCompactPosition> positions_;
    std::vector<BatchItem>          items_;
    std::vector<Value>              outScaled_;
    std::vector<PendingPly>         plySlots_;
    std::vector<std::size_t>        freePlySlots_;
    std::vector<PendingEvasion>     evasionSlots_;
    std::vector<std::size_t>        freeEvasionSlots_;
};

void gpu_worker_loop(const std::vector<GameRecord>& games,
                     std::atomic<std::size_t>&      nextGame,
                     const Eval::NNUE::Network&     net,
                     GpuEvaluator&                  gpu,
                     bool                           isPly1,
                     int                            batchSize,
                     WorkerStats&                   outStats) {
    auto pos = std::make_unique<Position>();

    if (isPly1)
    {
        GpuPly1Batcher batcher(net, gpu, batchSize, outStats);
        for (;;)
        {
            const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= games.size())
                break;

            pos->set(StartFenStr, false);
            for (std::size_t ply = 0; ply < games[gIdx].moves.size(); ++ply)
            {
                const MoveList<ALL> legalMoves(*pos);
                const Move          played = find_uci_move(*pos, games[gIdx].moves[ply], legalMoves);
                if (played == Move::none())
                    break;

                ++outStats.totalPlies;
                if (!batcher.process_ply(*pos, gIdx, static_cast<int>(ply), played))
                    return;

                pos->do_move(played);
            }
        }
        (void)batcher.flush();
    }
    else
    {
        GpuPly0Batcher batcher(net, gpu, batchSize, outStats);
        for (;;)
        {
            const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= games.size())
                break;

            pos->set(StartFenStr, false);
            for (std::size_t ply = 0; ply < games[gIdx].moves.size(); ++ply)
            {
                const MoveList<ALL> legalMoves(*pos);
                const Move          played = find_uci_move(*pos, games[gIdx].moves[ply], legalMoves);
                if (played == Move::none())
                    break;

                ++outStats.totalPlies;
                if (!pos->checkers())
                {
                    if (!batcher.push(*pos, gIdx, static_cast<int>(ply)))
                        return;
                }

                pos->do_move(played);
            }
        }
        (void)batcher.flush();
    }
}

#endif  // #ifdef USE_CUDA

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool write_json_summary(const std::string& path, const BatchAnalyzeResult& r, std::string& errOut) {
    std::ofstream out(path);
    if (!out)
    {
        errOut = "Failed to write JSON summary to: " + path;
        return false;
    }

    std::ostringstream hexSs;
    hexSs << "0x" << std::hex << std::setw(16) << std::setfill('0') << r.checksum;

    out << std::fixed << std::setprecision(4);
    out << "{\n"
        << "  \"ok\": " << (r.ok ? "true" : "false") << ",\n"
        << "  \"error\": \"" << json_escape(r.error) << "\",\n"
        << "  \"requestedMode\": \"" << json_escape(r.requestedMode) << "\",\n"
        << "  \"actualMode\": \"" << json_escape(r.actualMode) << "\",\n"
        << "  \"fallbackToCpu\": " << (r.fallbackToCpu ? "true" : "false") << ",\n"
        << "  \"level\": \"" << json_escape(r.level) << "\",\n"
        << "  \"threads\": " << r.threads << ",\n"
        << "  \"batchSize\": " << r.batchSize << ",\n"
        << "  \"games\": " << r.games << ",\n"
        << "  \"totalPlies\": " << r.totalPlies << ",\n"
        << "  \"evaluatedPlies\": " << r.evaluatedPlies << ",\n"
        << "  \"totalEvals\": " << r.totalEvals << ",\n"
        << "  \"inCheckChildren\": " << r.inCheckChildren << ",\n"
        << "  \"gpuEvals\": " << r.gpuEvals << ",\n"
        << "  \"gpuBatches\": " << r.gpuBatches << ",\n"
        << "  \"blunders\": " << r.blunders << ",\n"
        << "  \"mistakes\": " << r.mistakes << ",\n"
        << "  \"inaccuracies\": " << r.inaccuracies << ",\n"
        << "  \"totalCpl\": " << r.totalCpl << ",\n"
        << "  \"avgCpl\": " << r.avgCpl << ",\n"
        << "  \"elapsedMs\": " << r.elapsedMs << ",\n"
        << "  \"mevalsPerSec\": " << r.mevalsPerSec << ",\n"
        << "  \"checksum\": " << r.checksum << ",\n"
        << "  \"checksumHex\": \"" << hexSs.str() << "\"\n"
        << "}\n";
    return true;
}

}  // namespace

BatchAnalyzeResult run_batch_analyze(const BatchAnalyzeOptions& options,
                                     const Eval::NNUE::Network& net,
                                     GpuEvaluator*              gpuEvaluator) {
    BatchAnalyzeResult res;
    res.requestedMode = to_lower_ascii(options.mode);
    res.level         = to_lower_ascii(options.level.empty() ? std::string("ply1") : options.level);
    res.threads       = std::clamp(options.threads, 1, 128);
    res.batchSize     = std::clamp(options.batchSize, 1, 65536);

    if (res.requestedMode != "gpu" && res.requestedMode != "cpu"
        && res.requestedMode != "cpu-fresh")
    {
        res.error = "Invalid mode '" + options.mode + "' (expected gpu, cpu, or cpu-fresh).";
        return res;
    }
    if (res.level != "ply0" && res.level != "ply1")
    {
        res.error = "Invalid level '" + options.level + "' (expected ply0 or ply1).";
        return res;
    }
    if (options.gamesFile.empty())
    {
        res.error = "Missing games file path.";
        return res;
    }

    std::vector<GameRecord> games;
    if (!load_games_file(options.gamesFile, games, res.error))
        return res;
    res.games = games.size();

    bool useGpu = false;
#ifdef USE_CUDA
    if (res.requestedMode == "gpu")
    {
        if (gpuEvaluator != nullptr && gpuEvaluator->is_available() && gpuEvaluator->is_enabled())
        {
            useGpu         = true;
            res.actualMode = "gpu";
        }
        else
        {
            res.actualMode    = "cpu";
            res.fallbackToCpu = true;
        }
    }
    else
    {
        res.actualMode = res.requestedMode;
    }
#else
    if (res.requestedMode == "gpu")
    {
        res.actualMode    = "cpu";
        res.fallbackToCpu = true;
    }
    else
    {
        res.actualMode = res.requestedMode;
    }
    (void)gpuEvaluator;
#endif

    const bool isPly1 = (res.level == "ply1");
    const bool fresh  = (res.actualMode == "cpu-fresh");

    uint64_t gpuEvalsBefore   = 0;
    uint64_t gpuBatchesBefore = 0;
#ifdef USE_CUDA
    if (useGpu && gpuEvaluator != nullptr)
    {
        gpuEvalsBefore   = gpuEvaluator->gpu_evals();
        gpuBatchesBefore = gpuEvaluator->gpu_batches();
    }
#endif

    const auto               tStart = std::chrono::steady_clock::now();
    std::atomic<std::size_t> nextGame{0};
    std::vector<WorkerStats> threadStats(static_cast<std::size_t>(res.threads));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(res.threads));

    for (int t = 0; t < res.threads; ++t)
    {
        if (useGpu)
        {
#ifdef USE_CUDA
            workers.emplace_back(gpu_worker_loop, std::cref(games), std::ref(nextGame),
                                 std::cref(net), std::ref(*gpuEvaluator), isPly1, res.batchSize,
                                 std::ref(threadStats[t]));
#endif
        }
        else
        {
            workers.emplace_back(cpu_worker_loop, std::cref(games), std::ref(nextGame),
                                 std::cref(net), isPly1, fresh, std::ref(threadStats[t]));
        }
    }

    for (auto& w : workers)
        w.join();

    const auto tEnd = std::chrono::steady_clock::now();

    WorkerStats merged;
    for (const auto& ws : threadStats)
        merged.merge_from(ws);

    if (merged.hadError)
    {
        res.error = merged.error;
        return res;
    }

    res.totalPlies      = merged.totalPlies;
    res.evaluatedPlies  = merged.evaluatedPlies;
    res.totalEvals      = merged.totalEvals;
    res.inCheckChildren = merged.inCheckChildren;
    res.blunders        = merged.blunders;
    res.mistakes        = merged.mistakes;
    res.inaccuracies    = merged.inaccuracies;
    res.totalCpl        = merged.totalCpl;
    res.checksum        = merged.checksum;
    res.avgCpl =
      res.evaluatedPlies > 0 ? static_cast<double>(res.totalCpl) / res.evaluatedPlies : 0.0;
    res.elapsedMs =
      std::max(0.001, std::chrono::duration<double, std::milli>(tEnd - tStart).count());
    res.mevalsPerSec =
      (static_cast<double>(res.totalEvals) / 1.0e6) / (res.elapsedMs / 1000.0);

#ifdef USE_CUDA
    if (useGpu && gpuEvaluator != nullptr)
    {
        res.gpuEvals   = gpuEvaluator->gpu_evals() - gpuEvalsBefore;
        res.gpuBatches = gpuEvaluator->gpu_batches() - gpuBatchesBefore;
    }
#endif

    res.ok = true;
    if (!options.outJsonPath.empty())
    {
        std::string jsonErr;
        if (!write_json_summary(options.outJsonPath, res, jsonErr))
        {
            res.ok    = false;
            res.error = jsonErr;
        }
    }
    return res;
}

std::string format_batch_analyze_summary(const BatchAnalyzeResult& result) {
    if (!result.ok)
        return "[ERROR] batch_analyze failed: " + result.error;

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "[SUCCESS] batch_analyze completed\n"
       << "  mode=" << result.requestedMode << " actual_mode=" << result.actualMode
       << " fallback_to_cpu=" << (result.fallbackToCpu ? "true" : "false")
       << " level=" << result.level << " threads=" << result.threads
       << " batch_size=" << result.batchSize << "\n"
       << "  games=" << result.games << " total_plies=" << result.totalPlies
       << " evaluated_plies=" << result.evaluatedPlies << " total_evals=" << result.totalEvals
       << " in_check_children=" << result.inCheckChildren << "\n"
       << "  gpu_evals=" << result.gpuEvals << " gpu_batches=" << result.gpuBatches << "\n"
       << "  blunders=" << result.blunders << " mistakes=" << result.mistakes
       << " inaccuracies=" << result.inaccuracies << " total_cpl=" << result.totalCpl
       << " avg_cpl=" << result.avgCpl << "\n"
       << "  elapsed_ms=" << result.elapsedMs << " throughput=" << result.mevalsPerSec
       << " MEval/s\n"
       << "  checksum=0x" << std::hex << std::setw(16) << std::setfill('0') << result.checksum
       << std::dec << " (" << result.checksum << ")";
    return ss.str();
}

}  // namespace Stockfish::GPU
