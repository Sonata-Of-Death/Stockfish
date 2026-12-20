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
#include <cstddef>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <ratio>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../evaluate.h"
#include "../movegen.h"
#include "../nnue/network.h"  // IWYU pragma: keep
#include "../nnue/nnue_accumulator.h"
#include "../position.h"
#include "../types.h"

#ifdef USE_CUDA
    #include "cuda_common.h"
    #include "gpu_evaluator.h"
#endif

namespace Stockfish::GPU {

namespace {

constexpr const char* StartFenStr =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr std::size_t MaxAccStackSafeDepth = Eval::NNUE::AccumulatorStack::MaxSize - 12;

enum class InputFormat {
    UciTxt,
    Pgn,
    Epd
};

enum class OutputFormat {
    None,
    Json,
    Jsonl,
    Csv
};

struct GameRecord {
    std::string              id;
    std::string              startFen = StartFenStr;
    std::vector<std::string> moves;
    bool                     isSan = false;
    bool                     isEpd = false;
};

struct RecordStats {
    uint64_t plies          = 0;
    uint64_t evaluatedPlies = 0;
    uint64_t totalEvals     = 0;
    uint64_t blunders       = 0;
    uint64_t mistakes       = 0;
    uint64_t inaccuracies   = 0;
    uint64_t totalCpl       = 0;
    int32_t  rootScore      = 0;
    uint64_t checksum       = 0;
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

bool ends_with_icase(std::string_view text, std::string_view suffix) {
    if (text.size() < suffix.size())
        return false;
    const std::size_t off = text.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(text[off + i]))
            != std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    }
    return true;
}

InputFormat detect_input_format(std::string_view path) {
    if (ends_with_icase(path, ".pgn"))
        return InputFormat::Pgn;
    if (ends_with_icase(path, ".epd"))
        return InputFormat::Epd;
    return InputFormat::UciTxt;
}

OutputFormat detect_output_format(std::string_view path) {
    if (path.empty())
        return OutputFormat::None;
    if (ends_with_icase(path, ".jsonl"))
        return OutputFormat::Jsonl;
    if (ends_with_icase(path, ".csv"))
        return OutputFormat::Csv;
    return OutputFormat::Json;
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

std::string format_hex64(uint64_t value) {
    std::ostringstream ss;
    ss << "0x" << std::hex << std::setw(16) << std::setfill('0') << value;
    return ss.str();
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

PieceType char_to_piece_type(char c) {
    switch (c)
    {
        case 'N': return KNIGHT;
        case 'B': return BISHOP;
        case 'R': return ROOK;
        case 'Q': return QUEEN;
        case 'K': return KING;
        default: return NO_PIECE_TYPE;
    }
}

Move find_san_move(const Position& pos, std::string_view raw, const MoveList<ALL>& moves) {
    while (!raw.empty() && (raw.back() == '+' || raw.back() == '#' || raw.back() == '!' || raw.back() == '?'))
        raw.remove_suffix(1);
    if (raw.empty())
        return Move::none();

    if (raw == "O-O" || raw == "0-0")
    {
        for (const Move m : moves)
            if (m.type_of() == CASTLING && m.to_sq() > m.from_sq())
                return m;
        return Move::none();
    }
    if (raw == "O-O-O" || raw == "0-0-0")
    {
        for (const Move m : moves)
            if (m.type_of() == CASTLING && m.to_sq() < m.from_sq())
                return m;
        return Move::none();
    }

    PieceType promoPt = NO_PIECE_TYPE;
    const std::size_t eqPos = raw.find('=');
    if (eqPos != std::string_view::npos)
    {
        if (eqPos + 1 >= raw.size())
            return Move::none();
        promoPt = char_to_piece_type(static_cast<char>(std::toupper(static_cast<unsigned char>(raw[eqPos + 1]))));
        if (promoPt == NO_PIECE_TYPE || promoPt == KING)
            return Move::none();
        raw = raw.substr(0, eqPos);
    }

    PieceType pt = PAWN;
    if (!raw.empty() && std::isupper(static_cast<unsigned char>(raw[0])))
    {
        pt = char_to_piece_type(raw[0]);
        if (pt == NO_PIECE_TYPE)
            return Move::none();
        raw.remove_prefix(1);
    }

    std::string cleaned;
    cleaned.reserve(raw.size());
    for (char c : raw)
        if (c != 'x' && c != 'X')
            cleaned.push_back(c);

    if (cleaned.size() < 2)
        return Move::none();
    const char dstFileCh = cleaned[cleaned.size() - 2];
    const char dstRankCh = cleaned[cleaned.size() - 1];
    if (dstFileCh < 'a' || dstFileCh > 'h' || dstRankCh < '1' || dstRankCh > '8')
        return Move::none();

    const Square toSq   = make_square(File(dstFileCh - 'a'), Rank(dstRankCh - '1'));
    int          disF   = -1;
    int          disR   = -1;
    for (std::size_t i = 0; i + 2 < cleaned.size(); ++i)
    {
        const char ch = cleaned[i];
        if (ch >= 'a' && ch <= 'h')
            disF = ch - 'a';
        else if (ch >= '1' && ch <= '8')
            disR = ch - '1';
    }

    for (const Move m : moves)
    {
        if (m.to_sq() != toSq || type_of(pos.moved_piece(m)) != pt)
            continue;
        if (disF >= 0 && int(file_of(m.from_sq())) != disF)
            continue;
        if (disR >= 0 && int(rank_of(m.from_sq())) != disR)
            continue;
        if (promoPt != NO_PIECE_TYPE)
        {
            if (m.type_of() == PROMOTION && m.promotion_type() == promoPt)
                return m;
        }
        else if (m.type_of() != PROMOTION)
        {
            return m;
        }
    }
    return Move::none();
}

Move find_game_move(const Position& pos, const GameRecord& game, std::string_view token, const MoveList<ALL>& moves) {
    return game.isSan ? find_san_move(pos, token, moves) : find_uci_move(pos, token, moves);
}

void record_ply0_score(WorkerStats& stats,
                       RecordStats* recStats,
                       uint64_t     gameIdx,
                       int          ply,
                       int32_t      score) {
    const uint64_t h = hash_ply0(gameIdx, ply, score);
    ++stats.evaluatedPlies;
    ++stats.totalEvals;
    stats.checksum += h;
    if (recStats != nullptr)
    {
        ++recStats->evaluatedPlies;
        ++recStats->totalEvals;
        recStats->checksum += h;
        if (ply == 0)
            recStats->rootScore = score;
    }
}

void record_ply1_scores(WorkerStats& stats,
                        RecordStats* recStats,
                        uint64_t     gameIdx,
                        int          ply,
                        int32_t      bestScore,
                        int32_t      playedScore) {
    const int32_t  cpl = std::max<int32_t>(0, bestScore - playedScore);
    const uint64_t h   = hash_ply1(gameIdx, ply, bestScore, playedScore);
    stats.totalCpl += static_cast<uint64_t>(cpl);
    if (cpl >= 200)
        ++stats.blunders;
    else if (cpl >= 100)
        ++stats.mistakes;
    else if (cpl >= 50)
        ++stats.inaccuracies;
    ++stats.evaluatedPlies;
    stats.checksum += h;

    if (recStats != nullptr)
    {
        recStats->totalCpl += static_cast<uint64_t>(cpl);
        if (cpl >= 200)
            ++recStats->blunders;
        else if (cpl >= 100)
            ++recStats->mistakes;
        else if (cpl >= 50)
            ++recStats->inaccuracies;
        ++recStats->evaluatedPlies;
        recStats->checksum += h;
        if (ply == 0)
            recStats->rootScore = bestScore;
    }
}

bool is_pgn_result_token(std::string_view tok) {
    return tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*";
}

bool is_move_number_token(std::string_view tok) {
    if (tok.empty() || !std::isdigit(static_cast<unsigned char>(tok[0])))
        return false;
    std::size_t i = 0;
    while (i < tok.size() && std::isdigit(static_cast<unsigned char>(tok[i])))
        ++i;
    while (i < tok.size() && tok[i] == '.')
        ++i;
    return i == tok.size();
}

void parse_pgn_movetext(std::string_view text, std::vector<std::string>& outMoves) {
    int         ravDepth = 0;
    std::size_t i        = 0;
    while (i < text.size())
    {
        const char ch = text[i];
        if (ch == '{')
        {
            const std::size_t end = text.find('}', i + 1);
            i                     = (end == std::string_view::npos) ? text.size() : end + 1;
            continue;
        }
        if (ch == ';')
        {
            const std::size_t end = text.find('\n', i + 1);
            i                     = (end == std::string_view::npos) ? text.size() : end + 1;
            continue;
        }
        if (ch == '(')
        {
            ++ravDepth;
            ++i;
            continue;
        }
        if (ch == ')')
        {
            if (ravDepth > 0)
                --ravDepth;
            ++i;
            continue;
        }
        if (ravDepth > 0 || std::isspace(static_cast<unsigned char>(ch)))
        {
            ++i;
            continue;
        }
        std::size_t end = i;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))
               && text[end] != '{' && text[end] != '}' && text[end] != '(' && text[end] != ')'
               && text[end] != ';')
            ++end;

        const std::string_view tok = text.substr(i, end - i);
        i                          = end;
        if (tok.empty() || tok[0] == '$' || is_move_number_token(tok) || is_pgn_result_token(tok))
            continue;
        outMoves.emplace_back(tok);
    }
}

bool parse_pgn_tag(const std::string& line, std::string& keyOut, std::string& valOut) {
    if (line.size() < 5 || line[0] != '[' || line.back() != ']')
        return false;
    const std::size_t sp = line.find(' ');
    if (sp == std::string::npos || sp <= 1)
        return false;
    const std::size_t q1 = line.find('"', sp);
    const std::size_t q2 = line.rfind('"');
    if (q1 == std::string::npos || q2 == std::string::npos || q2 <= q1)
        return false;
    keyOut = line.substr(1, sp - 1);
    valOut = line.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

void finalize_pgn_game(std::string&             id,
                       std::string&             variant,
                       std::string&             fen,
                       std::string&             movetext,
                       std::size_t              gameSeq,
                       std::vector<GameRecord>& outGames) {
    const std::string varLower = to_lower_ascii(variant);
    const bool        validVar = varLower.empty() || varLower == "standard";
    if (validVar && !movetext.empty())
    {
        GameRecord rec;
        rec.id       = id.empty() ? ("pgn_" + std::to_string(gameSeq)) : id;
        rec.startFen = fen.empty() ? std::string(StartFenStr) : fen;
        rec.isSan    = true;
        parse_pgn_movetext(movetext, rec.moves);
        if (!rec.moves.empty())
            outGames.push_back(std::move(rec));
    }
    id.clear();
    variant.clear();
    fen.clear();
    movetext.clear();
}

bool load_pgn_file(std::ifstream& in, std::vector<GameRecord>& outGames) {
    std::string line, id, variant, fen, movetext;
    bool        inMoves = false;
    std::size_t seq     = 0;

    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;

        std::string key, val;
        if (parse_pgn_tag(line, key, val))
        {
            if (inMoves)
            {
                finalize_pgn_game(id, variant, fen, movetext, seq++, outGames);
                inMoves = false;
            }
            const std::string kLow = to_lower_ascii(key);
            if (kLow == "gameid" || (kLow == "event" && id.empty()))
                id = val;
            else if (kLow == "variant")
                variant = val;
            else if (kLow == "fen")
                fen = val;
        }
        else
        {
            inMoves = true;
            movetext.append(line);
            movetext.push_back('\n');
        }
    }
    if (inMoves)
        finalize_pgn_game(id, variant, fen, movetext, seq++, outGames);
    return !outGames.empty();
}

bool load_epd_file(std::ifstream& in, std::vector<GameRecord>& outGames) {
    std::string line;
    std::size_t idx = 0;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        std::size_t start = 0;
        while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start])))
            ++start;
        if (start >= line.size() || line[start] == '#' || line[start] == ';')
            continue;

        std::istringstream       ss(line.substr(start));
        std::vector<std::string> fields;
        std::string              tok;
        for (int f = 0; f < 4 && (ss >> tok); ++f)
            fields.push_back(std::move(tok));
        if (fields.size() < 4)
            continue;

        GameRecord rec;
        rec.startFen = fields[0] + " " + fields[1] + " " + fields[2] + " " + fields[3] + " 0 1";
        rec.isEpd    = true;
        rec.id       = "epd_" + std::to_string(idx);

        const std::size_t idPos = line.find("id \"", start);
        if (idPos != std::string::npos)
        {
            const std::size_t endQ = line.find('"', idPos + 4);
            if (endQ != std::string::npos)
                rec.id = line.substr(idPos + 4, endQ - (idPos + 4));
        }
        outGames.push_back(std::move(rec));
        ++idx;
    }
    return !outGames.empty();
}

bool load_uci_txt_file(std::ifstream& in, std::vector<GameRecord>& outGames) {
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
    return !outGames.empty();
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

    const InputFormat fmt = detect_input_format(path);
    bool              ok  = false;
    if (fmt == InputFormat::Pgn)
        ok = load_pgn_file(in, outGames);
    else if (fmt == InputFormat::Epd)
        ok = load_epd_file(in, outGames);
    else
        ok = load_uci_txt_file(in, outGames);

    if (!ok)
        errorOut = "No valid games or positions found in file: " + path;
    return ok;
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
                                WorkerStats&                   stats,
                                RecordStats*                   recStats) {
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
            if (recStats != nullptr)
                ++recStats->totalEvals;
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
                       WorkerStats&                   stats,
                       RecordStats*                   recStats) {
    accStack.reset();
    pos.set(game.startFen, false);

    if (game.isEpd)
    {
        ++stats.totalPlies;
        if (recStats != nullptr)
            ++recStats->plies;
        if (!pos.checkers())
            record_ply0_score(stats, recStats, gameIdx, 0,
                              static_cast<int32_t>(eval_cpu_position(net, pos, accStack, caches, fresh)));
        return;
    }

    std::size_t accDepth = 0;
    for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
    {
        const MoveList<ALL> legalMoves(pos);
        const Move          played = find_game_move(pos, game, game.moves[ply], legalMoves);
        if (played == Move::none())
            break;

        ++stats.totalPlies;
        if (recStats != nullptr)
            ++recStats->plies;
        if (!pos.checkers())
            record_ply0_score(stats, recStats, gameIdx, static_cast<int>(ply),
                              static_cast<int32_t>(eval_cpu_position(net, pos, accStack, caches, fresh)));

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

void eval_cpu_ply1_node(uint64_t                       gameIdx,
                        int                            ply,
                        Move                           played,
                        bool                           hasPlayed,
                        const Eval::NNUE::Network&     net,
                        Position&                      pos,
                        const MoveList<ALL>&           legalMoves,
                        Eval::NNUE::AccumulatorStack&  accStack,
                        Eval::NNUE::AccumulatorCaches& caches,
                        bool                           fresh,
                        WorkerStats&                   stats,
                        RecordStats*                   recStats) {
    if (legalMoves.size() == 0)
        return;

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
            if (recStats != nullptr)
                ++recStats->totalEvals;
        }
        else
        {
            ++stats.inCheckChildren;
            moveScore = eval_in_check_child_cpu(net, pos, accStack, caches, fresh, stats, recStats);
        }

        bestScore = std::max(bestScore, moveScore);
        if (hasPlayed && m == played)
            playedScore = moveScore;

        accStack.pop();
        pos.undo_move(m);
    }

    record_ply1_scores(stats, recStats, gameIdx, ply, bestScore,
                       hasPlayed ? playedScore : bestScore);
}

void run_cpu_game_ply1(uint64_t                       gameIdx,
                       const GameRecord&              game,
                       const Eval::NNUE::Network&     net,
                       Position&                      pos,
                       Eval::NNUE::AccumulatorStack&  accStack,
                       Eval::NNUE::AccumulatorCaches& caches,
                       bool                           fresh,
                       WorkerStats&                   stats,
                       RecordStats*                   recStats) {
    accStack.reset();
    pos.set(game.startFen, false);

    if (game.isEpd)
    {
        const MoveList<ALL> legalMoves(pos);
        ++stats.totalPlies;
        if (recStats != nullptr)
            ++recStats->plies;
        eval_cpu_ply1_node(gameIdx, 0, Move::none(), false, net, pos, legalMoves, accStack, caches,
                           fresh, stats, recStats);
        return;
    }

    std::size_t accDepth = 0;
    for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
    {
        const MoveList<ALL> legalMoves(pos);
        const Move          played = find_game_move(pos, game, game.moves[ply], legalMoves);
        if (played == Move::none())
            break;

        ++stats.totalPlies;
        if (recStats != nullptr)
            ++recStats->plies;
        eval_cpu_ply1_node(gameIdx, static_cast<int>(ply), played, true, net, pos, legalMoves,
                           accStack, caches, fresh, stats, recStats);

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
                     WorkerStats&                   outStats,
                     std::vector<RecordStats>*      perRecord) {
    auto pos      = std::make_unique<Position>();
    auto accStack = std::make_unique<Eval::NNUE::AccumulatorStack>();
    auto caches   = std::make_unique<Eval::NNUE::AccumulatorCaches>(net);

    for (;;)
    {
        const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
        if (gIdx >= games.size())
            break;

        RecordStats* rs = perRecord != nullptr ? &(*perRecord)[gIdx] : nullptr;
        if (isPly1)
            run_cpu_game_ply1(gIdx, games[gIdx], net, *pos, *accStack, *caches, fresh, outStats, rs);
        else
            run_cpu_game_ply0(gIdx, games[gIdx], net, *pos, *accStack, *caches, fresh, outStats, rs);
    }
}

#ifdef USE_CUDA

struct PendingPly {
    uint64_t gameIdx     = 0;
    int      ply         = 0;
    bool     hasPlayed   = true;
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
                   WorkerStats&               stats,
                   std::vector<RecordStats>*  perRecord) :
        net_(net),
        gpu_(gpu),
        batchSize_(batchSize),
        stats_(stats),
        perRecord_(perRecord) {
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
            RecordStats* rs = perRecord_ != nullptr ? &(*perRecord_)[metas_[i].gameIdx] : nullptr;
            record_ply0_score(stats_, rs, metas_[i].gameIdx, metas_[i].ply,
                              static_cast<int32_t>(outScaled_[i]));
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
    std::vector<RecordStats>*       perRecord_;
    std::vector<GpuCompactPosition> positions_;
    std::vector<Meta>               metas_;
    std::vector<Value>              outScaled_;
};

class GpuPly1Batcher {
   public:
    GpuPly1Batcher(const Eval::NNUE::Network& net,
                   GpuEvaluator&              gpu,
                   int                        batchSize,
                   WorkerStats&               stats,
                   std::vector<RecordStats>*  perRecord) :
        net_(net),
        gpu_(gpu),
        batchSize_(batchSize),
        stats_(stats),
        perRecord_(perRecord) {
        positions_.reserve(batchSize);
        items_.reserve(batchSize);
        outScaled_.resize(batchSize);
    }

    bool process_ply(Position& pos, uint64_t gameIdx, int ply, Move played, bool hasPlayed) {
        const MoveList<ALL> legalMoves(pos);
        if (legalMoves.size() == 0)
            return true;

        const std::size_t plySlot    = alloc_slot(plySlots_, freePlySlots_);
        plySlots_[plySlot].gameIdx   = gameIdx;
        plySlots_[plySlot].ply       = ply;
        plySlots_[plySlot].hasPlayed = hasPlayed;
        plySlots_[plySlot].remaining = 1;

        for (const Move m : legalMoves)
        {
            const bool isPlayed = hasPlayed && (m == played);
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
            complete_ply_slot(plySlot);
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
                if (perRecord_ != nullptr)
                    ++(*perRecord_)[plySlots_[item.targetSlot].gameIdx].totalEvals;
                apply_ply_child_score(item.targetSlot, item.isPlayed, -val);
            }
            else
            {
                PendingEvasion& ev = evasionSlots_[item.targetSlot];
                if (perRecord_ != nullptr)
                    ++(*perRecord_)[plySlots_[ev.plySlot].gameIdx].totalEvals;
                ev.minUsScore = std::min(ev.minUsScore, val);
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
    void complete_ply_slot(std::size_t plySlot) {
        const PendingPly& pp = plySlots_[plySlot];
        RecordStats*      rs = perRecord_ != nullptr ? &(*perRecord_)[pp.gameIdx] : nullptr;
        record_ply1_scores(stats_, rs, pp.gameIdx, pp.ply, pp.bestScore,
                           pp.hasPlayed ? pp.playedScore : pp.bestScore);
        release_slot(plySlots_, freePlySlots_, plySlot);
    }

    void apply_ply_child_score(std::size_t plySlot, bool isPlayed, int32_t score) {
        PendingPly& pp = plySlots_[plySlot];
        pp.bestScore   = std::max(pp.bestScore, score);
        if (isPlayed)
            pp.playedScore = score;
        if (--pp.remaining == 0)
            complete_ply_slot(plySlot);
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

        const std::size_t evSlot       = alloc_slot(evasionSlots_, freeEvasionSlots_);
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
    std::vector<RecordStats>*       perRecord_;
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
                     WorkerStats&                   outStats,
                     std::vector<RecordStats>*      perRecord) {
    auto pos = std::make_unique<Position>();

    if (isPly1)
    {
        GpuPly1Batcher batcher(net, gpu, batchSize, outStats, perRecord);
        for (;;)
        {
            const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= games.size())
                break;

            const GameRecord& game = games[gIdx];
            pos->set(game.startFen, false);
            if (game.isEpd)
            {
                ++outStats.totalPlies;
                if (perRecord != nullptr)
                    ++(*perRecord)[gIdx].plies;
                if (!batcher.process_ply(*pos, gIdx, 0, Move::none(), false))
                    return;
                continue;
            }

            for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
            {
                const MoveList<ALL> legalMoves(*pos);
                const Move          played = find_game_move(*pos, game, game.moves[ply], legalMoves);
                if (played == Move::none())
                    break;

                ++outStats.totalPlies;
                if (perRecord != nullptr)
                    ++(*perRecord)[gIdx].plies;
                if (!batcher.process_ply(*pos, gIdx, static_cast<int>(ply), played, true))
                    return;

                pos->do_move(played);
            }
        }
        (void)batcher.flush();
    }
    else
    {
        GpuPly0Batcher batcher(net, gpu, batchSize, outStats, perRecord);
        for (;;)
        {
            const std::size_t gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= games.size())
                break;

            const GameRecord& game = games[gIdx];
            pos->set(game.startFen, false);
            if (game.isEpd)
            {
                ++outStats.totalPlies;
                if (perRecord != nullptr)
                    ++(*perRecord)[gIdx].plies;
                if (!pos->checkers() && !batcher.push(*pos, gIdx, 0))
                    return;
                continue;
            }

            for (std::size_t ply = 0; ply < game.moves.size(); ++ply)
            {
                const MoveList<ALL> legalMoves(*pos);
                const Move          played = find_game_move(*pos, game, game.moves[ply], legalMoves);
                if (played == Move::none())
                    break;

                ++outStats.totalPlies;
                if (perRecord != nullptr)
                    ++(*perRecord)[gIdx].plies;
                if (!pos->checkers() && !batcher.push(*pos, gIdx, static_cast<int>(ply)))
                    return;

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

std::string csv_escape(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos)
        return s;
    std::string out = "\"";
    for (char c : s)
    {
        if (c == '"')
            out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool write_json_summary(const std::string& path, const BatchAnalyzeResult& r, std::string& errOut) {
    std::ofstream out(path);
    if (!out)
    {
        errOut = "Failed to write JSON summary to: " + path;
        return false;
    }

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
        << "  \"checksumHex\": \"" << format_hex64(r.checksum) << "\"\n"
        << "}\n";
    return true;
}

bool write_jsonl_output(const std::string&              path,
                        const std::vector<GameRecord>&  games,
                        const std::vector<RecordStats>& records,
                        const BatchAnalyzeResult&       r,
                        std::string&                    errOut) {
    std::ofstream out(path);
    if (!out)
    {
        errOut = "Failed to write JSONL output to: " + path;
        return false;
    }

    out << std::fixed << std::setprecision(4);
    for (std::size_t i = 0; i < games.size(); ++i)
    {
        const RecordStats& rs     = records[i];
        const double       avgCpl = rs.evaluatedPlies > 0
                                    ? static_cast<double>(rs.totalCpl) / rs.evaluatedPlies
                                    : 0.0;
        out << "{\"type\":\"record\",\"id\":\"" << json_escape(games[i].id)
            << "\",\"plies\":" << rs.plies
            << ",\"evaluatedPlies\":" << rs.evaluatedPlies
            << ",\"totalEvals\":" << rs.totalEvals
            << ",\"blunders\":" << rs.blunders
            << ",\"mistakes\":" << rs.mistakes
            << ",\"inaccuracies\":" << rs.inaccuracies
            << ",\"totalCpl\":" << rs.totalCpl
            << ",\"avgCpl\":" << avgCpl
            << ",\"rootScore\":" << rs.rootScore
            << ",\"checksumHex\":\"" << format_hex64(rs.checksum) << "\"}\n";
    }
    out << "{\"type\":\"summary\",\"ok\":true,\"actualMode\":\"" << json_escape(r.actualMode)
        << "\",\"fallbackToCpu\":" << (r.fallbackToCpu ? "true" : "false")
        << ",\"level\":\"" << json_escape(r.level)
        << "\",\"games\":" << r.games
        << ",\"totalEvals\":" << r.totalEvals
        << ",\"blunders\":" << r.blunders
        << ",\"mistakes\":" << r.mistakes
        << ",\"inaccuracies\":" << r.inaccuracies
        << ",\"totalCpl\":" << r.totalCpl
        << ",\"avgCpl\":" << r.avgCpl
        << ",\"elapsedMs\":" << r.elapsedMs
        << ",\"mevalsPerSec\":" << r.mevalsPerSec
        << ",\"checksumHex\":\"" << format_hex64(r.checksum) << "\"}\n";
    return true;
}

bool write_csv_output(const std::string&              path,
                      const std::vector<GameRecord>&  games,
                      const std::vector<RecordStats>& records,
                      std::string&                    errOut) {
    std::ofstream out(path);
    if (!out)
    {
        errOut = "Failed to write CSV output to: " + path;
        return false;
    }

    out << std::fixed << std::setprecision(4);
    out << "id,plies,evaluated_plies,total_evals,blunders,mistakes,inaccuracies,total_cpl,avg_cpl,root_score,checksum_hex\n";
    for (std::size_t i = 0; i < games.size(); ++i)
    {
        const RecordStats& rs     = records[i];
        const double       avgCpl = rs.evaluatedPlies > 0
                                    ? static_cast<double>(rs.totalCpl) / rs.evaluatedPlies
                                    : 0.0;
        out << csv_escape(games[i].id) << ',' << rs.plies << ',' << rs.evaluatedPlies << ','
            << rs.totalEvals << ',' << rs.blunders << ',' << rs.mistakes << ',' << rs.inaccuracies
            << ',' << rs.totalCpl << ',' << avgCpl << ',' << rs.rootScore << ','
            << format_hex64(rs.checksum) << '\n';
    }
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

    const bool         isPly1    = (res.level == "ply1");
    const bool         fresh     = (res.actualMode == "cpu-fresh");
    const OutputFormat outFmt    = detect_output_format(options.outJsonPath);
    const bool         wantRecs  = (outFmt == OutputFormat::Jsonl || outFmt == OutputFormat::Csv);
    std::vector<RecordStats> perRecord(wantRecs ? games.size() : 0);
    std::vector<RecordStats>* perRecordPtr = wantRecs ? &perRecord : nullptr;

#ifdef USE_CUDA
    uint64_t gpuEvalsBefore   = 0;
    uint64_t gpuBatchesBefore = 0;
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
                                 std::ref(threadStats[t]), perRecordPtr);
#endif
        }
        else
        {
            workers.emplace_back(cpu_worker_loop, std::cref(games), std::ref(nextGame),
                                 std::cref(net), isPly1, fresh, std::ref(threadStats[t]),
                                 perRecordPtr);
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
    std::string writeErr;
    bool        wrote = true;
    if (outFmt == OutputFormat::Json)
        wrote = write_json_summary(options.outJsonPath, res, writeErr);
    else if (outFmt == OutputFormat::Jsonl)
        wrote = write_jsonl_output(options.outJsonPath, games, perRecord, res, writeErr);
    else if (outFmt == OutputFormat::Csv)
        wrote = write_csv_output(options.outJsonPath, games, perRecord, writeErr);

    if (!wrote)
    {
        res.ok    = false;
        res.error = writeErr;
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
