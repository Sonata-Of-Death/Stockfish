#!/usr/bin/env python3
"""All-2,218-game GPU vs CPU Stockfish benchmark and chart generator."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_OUT_DIR = Path(
    r"C:\Users\Adham\.gemini\antigravity\brain\f88463f5-afe1-45af-b374-858b8490e9fa"
)
DEFAULT_PGN_DIR = Path(r"C:\Users\Adham\OneDrive\Desktop\chess test")
DEFAULT_UCI_FILE = DEFAULT_OUT_DIR / "scratch" / "games_2218_uci.txt"
DEFAULT_JSON_FILE = DEFAULT_OUT_DIR / "scratch" / "bench_2218_results.json"

FILES = "abcdefgh"
RANKS = "12345678"
KNIGHT_OFFS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
BISHOP_DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
ROOK_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
KING_OFFS = BISHOP_DIRS + ROOK_DIRS


class ChessBoard:
    """Minimal legal chess board supporting SAN-to-UCI resolution."""

    def __init__(self) -> None:
        self.grid: list[list[str]] = [["." for _ in range(8)] for _ in range(8)]
        for f in range(8):
            self.grid[0][f] = "RNBQKBNR"[f]
            self.grid[1][f] = "P"
            self.grid[6][f] = "p"
            self.grid[7][f] = "rnbqkbnr"[f]
        self.white_turn = True
        self.castling = {"K": True, "Q": True, "k": True, "q": True}
        self.ep: tuple[int, int] | None = None

    def clone(self) -> ChessBoard:
        b = ChessBoard.__new__(ChessBoard)
        b.grid = [row[:] for row in self.grid]
        b.white_turn = self.white_turn
        b.castling = dict(self.castling)
        b.ep = self.ep
        return b

    @staticmethod
    def is_white(p: str) -> bool:
        return "A" <= p <= "Z"

    def own_piece(self, p: str) -> bool:
        return p != "." and (self.is_white(p) == self.white_turn)

    def enemy_piece(self, p: str) -> bool:
        return p != "." and (self.is_white(p) != self.white_turn)

    def king_pos(self, white: bool) -> tuple[int, int]:
        target = "K" if white else "k"
        for r in range(8):
            for f in range(8):
                if self.grid[r][f] == target:
                    return r, f
        raise ValueError("Missing king")

    def square_attacked(self, r: int, f: int, by_white: bool) -> bool:
        p_dir = -1 if by_white else 1
        for df in (-1, 1):
            pr, pf = r + p_dir, f + df
            if 0 <= pr < 8 and 0 <= pf < 8 and self.grid[pr][pf] == ("P" if by_white else "p"):
                return True
        n_tok = "N" if by_white else "n"
        k_tok = "K" if by_white else "k"
        for tok, offs in ((n_tok, KNIGHT_OFFS), (k_tok, KING_OFFS)):
            for dr, df in offs:
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8 and self.grid[nr][nf] == tok:
                    return True
        return self._ray_attacked(r, f, by_white)

    def _ray_attacked(self, r: int, f: int, by_white: bool) -> bool:
        b_toks = {"B", "Q"} if by_white else {"b", "q"}
        r_toks = {"R", "Q"} if by_white else {"r", "q"}
        for dirs, toks in ((BISHOP_DIRS, b_toks), (ROOK_DIRS, r_toks)):
            for dr, df in dirs:
                cr, cf = r + dr, f + df
                while 0 <= cr < 8 and 0 <= cf < 8:
                    p = self.grid[cr][cf]
                    if p != ".":
                        if p in toks:
                            return True
                        break
                    cr, cf = cr + dr, cf + df
        return False

    def in_check(self, white: bool) -> bool:
        kr, kf = self.king_pos(white)
        return self.square_attacked(kr, kf, not white)

    def _apply_raw(self, r1: int, f1: int, r2: int, f2: int, promo: str) -> ChessBoard:
        nb = self.clone()
        piece = nb.grid[r1][f1]
        kind = piece.upper()
        if kind == "P" and nb.ep == (r2, f2) and nb.grid[r2][f2] == ".":
            nb.grid[r1][f2] = "."
        nb.grid[r1][f1] = "."
        nb.grid[r2][f2] = (promo.upper() if self.white_turn else promo.lower()) if promo else piece
        if kind == "K" and abs(f2 - f1) == 2:
            rf1, rf2 = (7, 5) if f2 > f1 else (0, 3)
            nb.grid[r1][rf2], nb.grid[r1][rf1] = nb.grid[r1][rf1], "."
        self._update_rights(nb, piece, r1, f1, r2, f2)
        nb.ep = ((r1 + r2) // 2, f1) if kind == "P" and abs(r2 - r1) == 2 else None
        nb.white_turn = not self.white_turn
        return nb

    @staticmethod
    def _update_rights(nb: ChessBoard, piece: str, r1: int, f1: int, r2: int, f2: int) -> None:
        if piece == "K":
            nb.castling["K"] = nb.castling["Q"] = False
        elif piece == "k":
            nb.castling["k"] = nb.castling["q"] = False
        rook_map = {(0, 0): "Q", (0, 7): "K", (7, 0): "q", (7, 7): "k"}
        for sq in ((r1, f1), (r2, f2)):
            if sq in rook_map:
                nb.castling[rook_map[sq]] = False

    def _pawn_moves(self, r: int, f: int, out: list[tuple[int, int, int, int, str]]) -> None:
        d = 1 if self.white_turn else -1
        start_r, promo_r = (1, 7) if self.white_turn else (6, 0)
        if 0 <= r + d < 8 and self.grid[r + d][f] == ".":
            for pr in ("qrbn" if r + d == promo_r else ("",)):
                out.append((r, f, r + d, f, pr))
            if r == start_r and self.grid[r + 2 * d][f] == ".":
                out.append((r, f, r + 2 * d, f, ""))
        for df in (-1, 1):
            nr, nf = r + d, f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and (self.enemy_piece(self.grid[nr][nf]) or self.ep == (nr, nf)):
                for pr in ("qrbn" if nr == promo_r else ("",)):
                    out.append((r, f, nr, nf, pr))

    def _castle_moves(self, out: list[tuple[int, int, int, int, str]]) -> None:
        r = 0 if self.white_turn else 7
        if self.in_check(self.white_turn):
            return
        ks, qs = ("K", "Q") if self.white_turn else ("k", "q")
        if self.castling[ks] and self.grid[r][5] == "." and self.grid[r][6] == ".":
            if not self.square_attacked(r, 5, not self.white_turn) and not self.square_attacked(r, 6, not self.white_turn):
                out.append((r, 4, r, 6, ""))
        if self.castling[qs] and self.grid[r][3] == "." and self.grid[r][2] == "." and self.grid[r][1] == ".":
            if not self.square_attacked(r, 3, not self.white_turn) and not self.square_attacked(r, 2, not self.white_turn):
                out.append((r, 4, r, 2, ""))

    def _step_moves(self, r: int, f: int, offs: list[tuple[int, int]], out: list[tuple[int, int, int, int, str]]) -> None:
        for dr, df in offs:
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and not self.own_piece(self.grid[nr][nf]):
                out.append((r, f, nr, nf, ""))

    def _ray_moves(self, r: int, f: int, dirs: list[tuple[int, int]], out: list[tuple[int, int, int, int, str]]) -> None:
        for dr, df in dirs:
            cr, cf = r + dr, f + df
            while 0 <= cr < 8 and 0 <= cf < 8:
                t = self.grid[cr][cf]
                if t == ".":
                    out.append((r, f, cr, cf, ""))
                else:
                    if self.enemy_piece(t):
                        out.append((r, f, cr, cf, ""))
                    break
                cr, cf = cr + dr, cf + df

    def legal_moves(self) -> list[tuple[int, int, int, int, str]]:
        pseudo: list[tuple[int, int, int, int, str]] = []
        for r in range(8):
            for f in range(8):
                p = self.grid[r][f]
                if not self.own_piece(p):
                    continue
                k = p.upper()
                if k == "P":
                    self._pawn_moves(r, f, pseudo)
                elif k == "N":
                    self._step_moves(r, f, KNIGHT_OFFS, pseudo)
                elif k == "K":
                    self._step_moves(r, f, KING_OFFS, pseudo)
                elif k in ("B", "R", "Q"):
                    dirs = BISHOP_DIRS if k == "B" else (ROOK_DIRS if k == "R" else KING_OFFS)
                    self._ray_moves(r, f, dirs, pseudo)
        self._castle_moves(pseudo)
        return [m for m in pseudo if not self._apply_raw(*m).in_check(self.white_turn)]

    def san_to_uci(self, san: str) -> tuple[str, ChessBoard]:
        clean = san.rstrip("+#!?")
        if clean in ("O-O", "0-0"):
            r = 0 if self.white_turn else 7
            return f"e{r+1}g{r+1}", self._apply_raw(r, 4, r, 6, "")
        if clean in ("O-O-O", "0-0-0"):
            r = 0 if self.white_turn else 7
            return f"e{r+1}c{r+1}", self._apply_raw(r, 4, r, 2, "")
        m = re.fullmatch(r"([KQRBN])?([a-h])?([1-8])?x?([a-h][1-8])(?:=([QRBN]))?", clean)
        if not m:
            raise ValueError(f"Unrecognized SAN: {san}")
        piece_char, src_f, src_r, dst_sq, promo_u = m.groups()
        want_kind = piece_char or "P"
        dst_f, dst_r = FILES.index(dst_sq[0]), RANKS.index(dst_sq[1])
        want_promo = promo_u.lower() if promo_u else ""
        matches = [
            mv for mv in self.legal_moves()
            if self.grid[mv[0]][mv[1]].upper() == want_kind
            and mv[2] == dst_r and mv[3] == dst_f and mv[4] == want_promo
            and (src_f is None or FILES[mv[1]] == src_f)
            and (src_r is None or RANKS[mv[0]] == src_r)
        ]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous/illegal SAN {san} ({len(matches)} matches)")
        r1, f1, r2, f2, pr = matches[0]
        return f"{FILES[f1]}{RANKS[r1]}{FILES[f2]}{RANKS[r2]}{pr}", self._apply_raw(*matches[0])


def _strip_pgn_annotations(body: str) -> list[str]:
    out_chars: list[str] = []
    brace_d = paren_d = 0
    for ch in body:
        if ch == "{":
            brace_d += 1
        elif ch == "}":
            brace_d = max(0, brace_d - 1)
        elif brace_d == 0:
            if ch == "(":
                paren_d += 1
            elif ch == ")":
                paren_d = max(0, paren_d - 1)
            elif paren_d == 0:
                out_chars.append(ch)
    cleaned = re.sub(r"\$\d+", " ", "".join(out_chars))
    tokens: list[str] = []
    for tok in cleaned.split():
        if re.fullmatch(r"\d+\.+", tok) or tok in {"1-0", "0-1", "1/2-1/2", "*"}:
            continue
        tok = re.sub(r"^\d+\.+", "", tok)
        if tok:
            tokens.append(tok)
    return tokens


def parse_pgn_file(path: Path) -> tuple[str, dict[str, str], list[str]] | tuple[str, str]:
    """Parse one PGN file; returns ('ok', headers, moves) or ('skip', reason)."""
    text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    headers = dict(re.findall(r'^\[(\w+)\s+"([^"]*)"\]', text, flags=re.MULTILINE))
    variant = headers.get("Variant", "Standard")
    if variant != "Standard":
        return "skip", f"variant:{variant}"
    if "FEN" in headers:
        return "skip", "custom_fen"
    body_lines = [ln for ln in text.splitlines() if not ln.startswith("[") and not ln.startswith(";")]
    san_tokens = _strip_pgn_annotations(" ".join(body_lines))
    if not san_tokens:
        return "skip", "empty_moves"
    board = ChessBoard()
    uci_moves: list[str] = []
    try:
        for san in san_tokens:
            uci, board = board.san_to_uci(san)
            uci_moves.append(uci)
    except Exception as exc:
        return "skip", f"san_error:{exc}"
    return "ok", headers, uci_moves


def convert_all_pgns(pgn_dir: Path, out_uci_file: Path) -> dict[str, Any]:
    """Convert all valid standard PGN files in pgn_dir to <game_id>\\t<uci_moves>."""
    files = sorted(pgn_dir.glob("*.pgn"))
    if not files:
        raise FileNotFoundError(f"No PGN files found in {pgn_dir}")
    skip_counts: dict[str, int] = {}
    lines: list[str] = []
    total_plies, min_plies, max_plies = 0, 10**9, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(parse_pgn_file, files))
    for p, res in zip(files, results):
        if res[0] != "ok":
            reason = res[1].split(":")[0]
            skip_counts[reason] = skip_counts.get(reason, 0) + 1
            continue
        moves = res[2]
        n = len(moves)
        total_plies += n
        min_plies, max_plies = min(min_plies, n), max(max_plies, n)
        lines.append(f"{p.stem}\t{' '.join(moves)}")
    out_uci_file.parent.mkdir(parents=True, exist_ok=True)
    out_uci_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total_pgn_files": len(files),
        "valid_standard_games": len(lines),
        "skipped_games": len(files) - len(lines),
        "skip_reasons": skip_counts,
        "total_plies": total_plies,
        "mean_plies": round(total_plies / len(lines), 2) if lines else 0.0,
        "min_plies": min_plies if lines else 0,
        "max_plies": max_plies,
        "uci_file": str(out_uci_file),
    }


def query_nvidia_smi() -> tuple[float, float] | None:
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=2.0).strip().splitlines()[0]
        u_str, m_str = [p.strip() for p in out.split(",")[:2]]
        return float(u_str), float(m_str)
    except Exception:
        return None


class NvidiaSmiSampler:
    """Background nvidia-smi poller for GPU utilization and VRAM sampling."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            return {"samples": 0, "avg_util_pct": 0.0, "max_util_pct": 0.0, "max_vram_mib": 0.0}
        utils, vrams = [s[0] for s in self.samples], [s[1] for s in self.samples]
        return {
            "samples": len(self.samples),
            "avg_util_pct": round(sum(utils) / len(utils), 2),
            "max_util_pct": round(max(utils), 2),
            "max_vram_mib": round(max(vrams), 1),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            s = query_nvidia_smi()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)


def run_uci_oneshot(
    exe: Path, commands: list[str], env_overrides: dict[str, str] | None = None, timeout: float = 600.0
) -> tuple[str, str, float]:
    env = os.environ.copy()
    env.update(env_overrides or {})
    payload = "\n".join([*commands, "quit"]) + "\n"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe)], input=payload, text=True, capture_output=True,
        cwd=str(exe.parent), env=env, timeout=timeout,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{exe.name} exited {proc.returncode}: {proc.stderr.strip()}")
    return proc.stdout, proc.stderr, dt


def parse_gpubench(gpu_exe: Path) -> dict[str, Any]:
    out, _, _ = run_uci_oneshot(gpu_exe, ["gpubench"], timeout=120.0)
    acc_m = re.search(
        r"mlp_max_err=(\d+),\s+full_max_err=(\d+),\s+delta_max_err=(\d+),\s+compact_max_err=(\d+)\s+\(raw=(\d+),\s+scaled=(\d+)\)",
        out,
    )
    batches: list[dict[str, Any]] = []
    pat = (
        r"Batch\s+(\d+):\s+MLP\s+([0-9.]+)\s+MEval/s\s+\(([0-9.]+)\s+us\)\s*\|\s*"
        r"FULL\s+([0-9.]+)\s+MEval/s\s+\(([0-9.]+)\s+us\)\s*\|\s*"
        r"Compact-\d+\s+([0-9.]+)\s+MEval/s\s+\(([0-9.]+)\s+us\)"
    )
    for m in re.finditer(pat, out):
        batches.append({
            "batch_size": int(m.group(1)),
            "mlp_mevals_s": float(m.group(2)), "mlp_us": float(m.group(3)),
            "full_mevals_s": float(m.group(4)), "full_us": float(m.group(5)),
            "compact_mevals_s": float(m.group(6)), "compact_us": float(m.group(7)),
        })
    c8_m = re.search(r"Compact-8192:\s+([0-9.]+)\s+MEval/s\s+\(([0-9.]+)\s+us\)", out)
    d_m = re.search(r"Delta\s+(\d+):\s+([0-9.]+)\s+MEval/s\s+\(([0-9.]+)\s+us\)", out)
    if not acc_m or int(acc_m.group(4)) != 0:
        raise AssertionError(f"Expected compact_max_err=0 in gpubench:\n{out}")
    return {
        "raw": out.strip(),
        "accuracy": {
            "mlp_max_err": int(acc_m.group(1)),
            "full_max_err": int(acc_m.group(2)),
            "delta_max_err": int(acc_m.group(3)),
            "compact_max_err": int(acc_m.group(4)),
            "compact_raw_err": int(acc_m.group(5)),
            "compact_scaled_err": int(acc_m.group(6)),
        },
        "batches": batches,
        "compact_8192": {"mevals_s": float(c8_m.group(1)), "us": float(c8_m.group(2))} if c8_m else {},
        "delta_256": {
            "children": int(d_m.group(1)),
            "mevals_s": float(d_m.group(2)),
            "us": float(d_m.group(3)),
        } if d_m else {},
    }


def run_batch_case(
    exe: Path, mode: str, uci_file: Path, level: str, threads: int,
    batch_size: int, out_json: Path, env: dict[str, str] | None = None, sample_gpu: bool = False,
) -> dict[str, Any]:
    """Run one batch_analyze command and return its JSON output + wall time + GPU stats."""
    sampler = NvidiaSmiSampler(0.05) if sample_gpu else None
    if sampler:
        sampler.start()
    try:
        cmd = f"batch_analyze {mode} {uci_file} {level} {threads} {batch_size} {out_json}"
        out, _, wall_s = run_uci_oneshot(exe, [cmd], env_overrides=env, timeout=1800.0)
    finally:
        gpu_stats = sampler.stop() if sampler else {"samples": 0, "avg_util_pct": 0.0, "max_util_pct": 0.0, "max_vram_mib": 0.0}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    if not data.get("ok"):
        raise RuntimeError(f"batch_analyze failed ({mode}/{level}): {data}")
    data["processWallMs"] = round(wall_s * 1000.0, 2)
    data["gamesPerSec"] = round(data["games"] / (data["elapsedMs"] / 1000.0), 2) if data["elapsedMs"] > 0 else 0.0
    data["gpuStats"] = gpu_stats
    data["stdoutSummary"] = out.strip().splitlines()[-10:]
    return data


def _official_worker(exe: Path, games_slice: list[list[str]]) -> tuple[int, int, str]:
    """Persistent UCI worker analyzing assigned games at depth 1."""
    proc = subprocess.Popen(
        [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, cwd=str(exe.parent), bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    nnue_info = ""
    total_plies, total_nodes = 0, 0
    try:
        proc.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 16\nisready\n")
        proc.stdin.flush()
        for ln in proc.stdout:
            if ln.strip() == "readyok":
                break
        for moves in games_slice:
            proc.stdin.write("ucinewgame\n")
            for ply in range(len(moves)):
                prefix = "position startpos" + (f" moves {' '.join(moves[:ply])}" if ply > 0 else "")
                proc.stdin.write(f"{prefix}\ngo depth 1\n")
                proc.stdin.flush()
                for ln in proc.stdout:
                    s = ln.strip()
                    if not nnue_info and "NNUE evaluation using" in s:
                        nnue_info = s
                    if s.startswith("info ") and " nodes " in s:
                        m = re.search(r"\bnodes\s+(\d+)", s)
                        if m:
                            last_nodes = int(m.group(1))
                    if s.startswith("bestmove "):
                        total_plies += 1
                        total_nodes += last_nodes if "last_nodes" in locals() else 0
                        break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=15.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return total_plies, total_nodes, nnue_info


def run_official_sf19_subset(
    official_exe: Path, uci_file: Path, subset_games: int = 100, workers: int = 16, total_valid_games: int = 2191
) -> dict[str, Any]:
    """Measure Official SF19 CPU depth-1 analysis across 16 parallel UCI workers on 100 games."""
    lines = uci_file.read_text(encoding="utf-8").splitlines()[:subset_games]
    games = [ln.split("\t")[1].split() for ln in lines if "\t" in ln]
    slices = [games[i::workers] for i in range(workers) if games[i::workers]]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slices)) as pool:
        results = list(pool.map(lambda s: _official_worker(official_exe, s), slices))
    elapsed_s = time.perf_counter() - t0
    plies = sum(r[0] for r in results)
    nodes = sum(r[1] for r in results)
    nnue_info = next((r[2] for r in results if r[2]), "")
    scale = total_valid_games / len(games) if games else 1.0
    return {
        "subsetGames": len(games),
        "workers": len(slices),
        "pliesEvaluated": plies,
        "totalNodes": nodes,
        "elapsedMs": round(elapsed_s * 1000.0, 2),
        "pliesPerSec": round(plies / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "nodesPerSec": round(nodes / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "gamesPerSec": round(len(games) / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "extrapolated2191GamesSec": round(elapsed_s * scale, 2),
        "nnueInfo": nnue_info,
        "note": "UCI pipe overhead + depth 1 search + embedded nn-1a298aa575a0.nnue (109 MiB)",
    }


def run_bench_parity(gpu_exe: Path, cpu_exe: Path) -> dict[str, Any]:
    cases = [
        ("gpu_hybrid", gpu_exe, ["setoption name GPUMode value hybrid"], {}),
        ("gpu_cpu_mode", gpu_exe, ["setoption name GPUMode value cpu"], {}),
        ("fallback_nogpu", gpu_exe, ["setoption name GPUMode value hybrid"], {"CUDA_VISIBLE_DEVICES": "-1"}),
        ("cpu_only_build", cpu_exe, [], {}),
    ]
    out: dict[str, Any] = {}
    for key, exe, opts, env in cases:
        _, err, _ = run_uci_oneshot(exe, [*opts, "bench 16 1 12"], env_overrides=env, timeout=240.0)
        nodes_m = re.search(r"Nodes searched\s*:\s*(\d+)", err)
        nps_m = re.search(r"Nodes/second\s*:\s*(\d+)", err)
        time_m = re.search(r"Total time \(ms\)\s*:\s*(\d+)", err)
        nodes = int(nodes_m.group(1)) if nodes_m else 0
        if nodes != 1539078:
            raise AssertionError(f"bench 16 1 12 node mismatch on {key}: {nodes}")
        out[key] = {
            "nodes": nodes,
            "nps": int(nps_m.group(1)) if nps_m else 0,
            "time_ms": int(time_m.group(1)) if time_m else 0,
        }
    return out


def assert_level_parity(runs: dict[str, dict[str, Any]], level: str) -> dict[str, Any]:
    keys = ("games", "totalPlies", "evaluatedPlies", "totalEvals", "blunders", "mistakes", "inaccuracies", "totalCpl", "checksumHex")
    ref_name = "gpu"
    ref = {k: runs[ref_name][k] for k in keys}
    for name, res in runs.items():
        cur = {k: res[k] for k in keys}
        if cur != ref:
            raise AssertionError(f"{level} parity mismatch between {ref_name} and {name}: {ref} vs {cur}")
    if runs["fallback_nogpu"]["actualMode"] != "cpu" or not runs["fallback_nogpu"]["fallbackToCpu"]:
        raise AssertionError(f"{level} fallback_nogpu did not fall back cleanly: {runs['fallback_nogpu']}")
    if runs["gpu"]["actualMode"] != "gpu" or runs["gpu"]["fallbackToCpu"]:
        raise AssertionError(f"{level} gpu run did not execute on GPU: {runs['gpu']}")
    return {"verified": True, "checksumHex": ref["checksumHex"], "totalEvals": ref["totalEvals"]}


def apply_dark_theme() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d", "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3", "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9", "grid.color": "#21262d",
        "legend.facecolor": "#161b22", "legend.edgecolor": "#30363d",
        "font.family": "DejaVu Sans", "font.size": 10,
    })


def chart_total_time(data: dict[str, Any], out_path: Path) -> None:
    apply_dark_theme()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
    p0 = data["ply0"]
    p0_items = [
        ("RTX 5050 GPU\n(16T, B8192)", p0["gpu"]["elapsedMs"] / 1000.0, "#3fb950"),
        ("16T CPU\nIncremental", p0["cpu_16t"]["elapsedMs"] / 1000.0, "#58a6ff"),
        ("16T CPU\nFresh-Pos", p0["cpu_fresh_16t"]["elapsedMs"] / 1000.0, "#79c0ff"),
        ("No-GPU Fallback\n(CUDA_VIS=-1)", p0["fallback_nogpu"]["elapsedMs"] / 1000.0, "#d29922"),
        ("1T CPU\nIncremental", p0["cpu_1t"]["elapsedMs"] / 1000.0, "#a371f7"),
    ]
    _plot_time_bars(ax0, p0_items, "Level 0 (ply0): 136,698 Static Evals across 2,191 Games")

    p1 = data["ply1"]
    sf19 = data["official_sf19_100"]
    p1_items = [
        ("RTX 5050 GPU\n(16T, B8192)", p1["gpu"]["elapsedMs"] / 1000.0, "#3fb950"),
        ("16T CPU\nIncremental", p1["cpu_16t"]["elapsedMs"] / 1000.0, "#58a6ff"),
        ("CPU-Only Build\n(16T Incr.)", p1["cpu_only_build"]["elapsedMs"] / 1000.0, "#bc8cff"),
        ("No-GPU Fallback\n(CUDA_VIS=-1)", p1["fallback_nogpu"]["elapsedMs"] / 1000.0, "#d29922"),
        ("16T CPU\nFresh-Pos", p1["cpu_fresh_16t"]["elapsedMs"] / 1000.0, "#f78166"),
        ("Official SF19*\n(Extrap. 2,191g)", sf19["extrapolated2191GamesSec"], "#8b949e"),
    ]
    _plot_time_bars(ax1, p1_items, f"Level 1 (ply1): {p1['gpu']['totalEvals']:,} Evals + Blunder/ACPL")
    ax1.annotate(
        f"*Official SF19 measured 100 games in {sf19['elapsedMs']/1000:.2f}s (16 UCI pipes, depth 1, nn-1a298aa575a0)",
        xy=(0.02, 0.94), xycoords="axes fraction", fontsize=8, color="#c9d1d9",
    )
    fig.suptitle("All 2,218 PGN Files (2,191 Valid Standard Games): Total Analysis Time (Lower is Better)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_time_bars(ax: Any, items: list[tuple[str, float, str]], title: str) -> None:
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[2] for x in items]
    bars = ax.barh(labels, vals, color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    max_v = max(vals) if vals else 1.0
    ax.set_xlim(0, max_v * 1.28)
    gpu_t = vals[0] if vals[0] > 0 else 1e-6
    for b, v in zip(bars, vals):
        ratio = v / gpu_t
        lbl = f"{v:.3f}s" if ratio <= 1.05 else f"{v:.2f}s ({ratio:.1f}x)"
        ax.text(v + max_v * 0.015, b.get_y() + b.get_height() / 2, lbl, va="center", ha="left", fontsize=8.5)


def chart_throughput(data: dict[str, Any], out_path: Path) -> None:
    apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)
    gb = data["gpubench"]
    b4096 = next(b for b in gb["batches"] if b["batch_size"] == 4096)
    k_items = [
        ("MLP-4096", b4096["mlp_mevals_s"], "#3fb950"),
        ("Compact-4096", b4096["compact_mevals_s"], "#58a6ff"),
        ("Compact-8192", gb["compact_8192"]["mevals_s"], "#79c0ff"),
        ("FULL-4096", b4096["full_mevals_s"], "#a371f7"),
        ("Delta-256", gb["delta_256"]["mevals_s"], "#d29922"),
    ]
    bars1 = ax1.bar([x[0] for x in k_items], [x[1] for x in k_items], color=[x[2] for x in k_items], width=0.55)
    ax1.set_title("RTX 5050 CUDA Kernel Peak Throughput (gpubench)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Throughput (MEval/s)")
    ax1.set_ylim(0, max(x[1] for x in k_items) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    p1 = data["ply1"]
    e_items = [
        ("RTX 5050 GPU\n(ply1 B8192)", p1["gpu"]["mevalsPerSec"], p1["gpu"]["gamesPerSec"], "#3fb950"),
        ("16T CPU Incr.\n(ply1)", p1["cpu_16t"]["mevalsPerSec"], p1["cpu_16t"]["gamesPerSec"], "#58a6ff"),
        ("CPU-Only Build\n(ply1 16T)", p1["cpu_only_build"]["mevalsPerSec"], p1["cpu_only_build"]["gamesPerSec"], "#bc8cff"),
        ("No-GPU Fallback\n(ply1 16T)", p1["fallback_nogpu"]["mevalsPerSec"], p1["fallback_nogpu"]["gamesPerSec"], "#d29922"),
        ("16T CPU Fresh\n(ply1)", p1["cpu_fresh_16t"]["mevalsPerSec"], p1["cpu_fresh_16t"]["gamesPerSec"], "#f78166"),
    ]
    bars2 = ax2.barh([x[0] for x in e_items], [x[1] for x in e_items], color=[x[3] for x in e_items], height=0.55)
    ax2.invert_yaxis()
    ax2.set_title("End-to-End 2,191-Game Level-1 Throughput (MEval/s & Games/s)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Effective Throughput (MEval/s)")
    max_m = max(x[1] for x in e_items)
    ax2.set_xlim(0, max_m * 1.42)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for b, (_, mval, gval, _) in zip(bars2, e_items):
        ax2.text(mval + max_m * 0.02, b.get_y() + b.get_height() / 2, f"{mval:.2f} MEval/s ({gval:.0f} games/s)", va="center", ha="left", fontsize=8.5)

    fig.suptitle("Raw CUDA Kernel vs End-to-End 2,191-Game Pipeline Throughput", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def chart_blunders_parity(data: dict[str, Any], out_path: Path) -> None:
    apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)
    p1 = data["ply1"]
    targets = [
        ("RTX 5050 GPU", "gpu", "#3fb950"),
        ("16T CPU Incr.", "cpu_16t", "#58a6ff"),
        ("16T CPU Fresh", "cpu_fresh_16t", "#79c0ff"),
        ("No-GPU Fallback", "fallback_nogpu", "#d29922"),
        ("CPU-Only Build", "cpu_only_build", "#bc8cff"),
    ]
    cats = ["Blunders (>=300cp)", "Mistakes (100-299cp)", "Inaccuracies (50-99cp)"]
    x = np.arange(len(cats))
    w = 0.15
    max_c = 0
    for idx, (lbl, key, color) in enumerate(targets):
        r = p1[key]
        vals = [r["blunders"], r["mistakes"], r["inaccuracies"]]
        max_c = max(max_c, *vals)
        bars = ax1.bar(x + (idx - 2) * w, vals, width=w, label=lbl, color=color)
        if idx == 0:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + max_c * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Total Count Across 2,191 Games")
    ax1.set_ylim(0, max_c * 1.25)
    ax1.set_title(f"0-Error Parity: Blunders / Mistakes / Inaccuracies\n(ACPL = {p1['gpu']['avgCpl']:.4f}, Checksum = {p1['gpu']['checksumHex']})", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)

    g_stats = p1["gpu"]["gpuStats"]
    metrics = [
        ("Avg GPU Util (%)", g_stats["avg_util_pct"], "#3fb950"),
        ("Max GPU Util (%)", g_stats["max_util_pct"], "#58a6ff"),
        ("Peak VRAM (GiB x10)", g_stats["max_vram_mib"] / 102.4, "#a371f7"),
    ]
    bars_g = ax2.bar([m[0] for m in metrics], [m[1] for m in metrics], color=[m[2] for m in metrics], width=0.5)
    ax2.set_title(f"RTX 5050 Telemetry During 2,191-Game ply1 Run\n(Peak VRAM = {g_stats['max_vram_mib']:.0f} MiB, {g_stats['samples']} samples)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Value (% or GiB x10)")
    ax2.set_ylim(0, max([m[1] for m in metrics] + [100.0]) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    lbls = [f"{g_stats['avg_util_pct']:.1f}%", f"{g_stats['max_util_pct']:.1f}%", f"{g_stats['max_vram_mib']:.0f} MiB"]
    for b, txt in zip(bars_g, lbls):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle("Exact Tactical Parity (0-Error Bitwise Checksum) & GPU Telemetry across 2,191 Games", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def chart_fallback_proof(data: dict[str, Any], out_path: Path) -> None:
    apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)
    bp = data["bench_parity"]
    b_items = [
        ("GPUMode=hybrid", "gpu_hybrid", "#3fb950"),
        ("GPUMode=cpu", "gpu_cpu_mode", "#58a6ff"),
        ("CUDA_VISIBLE_\nDEVICES=-1", "fallback_nogpu", "#d29922"),
        ("CPU-Only Build", "cpu_only_build", "#a371f7"),
    ]
    nodes = [bp[k]["nodes"] for _, k, _ in b_items]
    bars1 = ax1.bar([x[0] for x in b_items], nodes, color=[x[2] for x in b_items], width=0.52)
    ax1.axhline(1539078, color="#f85149", linestyle="--", linewidth=1.2, label="Expected = 1,539,078")
    ax1.set_title("bench 16 1 12 Deterministic Node Parity", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Nodes Searched")
    ax1.set_ylim(0, max(nodes) * 1.25)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    for b, n in zip(bars1, nodes):
        ax1.text(b.get_x() + b.get_width() / 2, n + max(nodes) * 0.02, f"{n:,}\n[EXACT]", ha="center", va="bottom", fontsize=8.5)

    p1 = data["ply1"]
    fb_items = [
        ("batch_analyze gpu\n(RTX 5050 Active)", p1["gpu"], "#3fb950"),
        ("batch_analyze gpu\n(CUDA_VISIBLE_DEVICES=-1\n-> Auto CPU Fallback)", p1["fallback_nogpu"], "#d29922"),
        ("batch_analyze cpu\n(16T Incremental)", p1["cpu_16t"], "#58a6ff"),
        ("CPU-Only Build\n(STOCKFISH_USE_CUDA=OFF)", p1["cpu_only_build"], "#a371f7"),
    ]
    times = [x[1]["elapsedMs"] / 1000.0 for x in fb_items]
    bars2 = ax2.barh([x[0] for x in fb_items], times, color=[x[2] for x in fb_items], height=0.52)
    ax2.invert_yaxis()
    ax2.set_title("batch_analyze ply1 Fallback & Checksum Parity", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Elapsed Time (seconds)")
    ax2.set_xlim(0, max(times) * 1.55)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for b, (_, rec, _) in zip(bars2, fb_items):
        t = rec["elapsedMs"] / 1000.0
        tag = f"{t:.2f}s | {rec['actualMode']} | {rec['checksumHex']}"
        ax2.text(t + max(times) * 0.02, b.get_y() + b.get_height() / 2, tag, va="center", ha="left", fontsize=8)

    fig.suptitle("Automatic No-GPU CPU Fallback & Deterministic Search/Analysis Proof", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_charts(data: dict[str, Any], chart_dir: Path) -> list[Path]:
    chart_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        chart_dir / "chart_2218_total_time.png",
        chart_dir / "chart_2218_throughput.png",
        chart_dir / "chart_2218_blunders_parity.png",
        chart_dir / "chart_2218_fallback_proof.png",
    ]
    chart_total_time(data, paths[0])
    chart_throughput(data, paths[1])
    chart_blunders_parity(data, paths[2])
    chart_fallback_proof(data, paths[3])
    return paths


def run_all_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    gpu_exe, cpu_exe, official_exe = args.gpu_exe.resolve(), args.cpu_exe.resolve(), args.official_exe.resolve()
    for exe in (gpu_exe, cpu_exe, official_exe):
        if not exe.is_file():
            raise FileNotFoundError(f"Executable not found: {exe}")

    scratch = args.out_json.parent
    scratch.mkdir(parents=True, exist_ok=True)
    print("[STEP 1/6] Converting all 2,218 PGN files to UCI...")
    prep = convert_all_pgns(args.pgn_dir, args.uci_file)
    print(f"[INFO] Valid standard games: {prep['valid_standard_games']}, total plies: {prep['total_plies']}")

    print("[STEP 2/6] Running gpubench and gpuinfo on RTX 5050...")
    gpuinfo_out, _, _ = run_uci_oneshot(gpu_exe, ["gpuinfo"])
    idle_sample = query_nvidia_smi()
    gpubench_res = parse_gpubench(gpu_exe)

    print("[STEP 3/6] Running Level-0 (ply0) across all 2,191 games...")
    ply0 = {
        "gpu": run_batch_case(gpu_exe, "gpu", args.uci_file, "ply0", 16, 8192, scratch / "ply0_gpu.json", sample_gpu=True),
        "cpu_16t": run_batch_case(gpu_exe, "cpu", args.uci_file, "ply0", 16, 8192, scratch / "ply0_cpu16.json"),
        "cpu_fresh_16t": run_batch_case(gpu_exe, "cpu-fresh", args.uci_file, "ply0", 16, 8192, scratch / "ply0_fresh16.json"),
        "cpu_1t": run_batch_case(gpu_exe, "cpu", args.uci_file, "ply0", 1, 8192, scratch / "ply0_cpu1.json"),
        "fallback_nogpu": run_batch_case(gpu_exe, "gpu", args.uci_file, "ply0", 16, 8192, scratch / "ply0_fb.json", env={"CUDA_VISIBLE_DEVICES": "-1"}),
    }
    p0_parity = assert_level_parity(ply0, "ply0")

    print("[STEP 4/6] Running Level-1 (ply1) across all 2,191 games...")
    ply1 = {
        "gpu": run_batch_case(gpu_exe, "gpu", args.uci_file, "ply1", 16, 8192, scratch / "ply1_gpu.json", sample_gpu=True),
        "cpu_16t": run_batch_case(gpu_exe, "cpu", args.uci_file, "ply1", 16, 8192, scratch / "ply1_cpu16.json"),
        "cpu_fresh_16t": run_batch_case(gpu_exe, "cpu-fresh", args.uci_file, "ply1", 16, 8192, scratch / "ply1_fresh16.json"),
        "fallback_nogpu": run_batch_case(gpu_exe, "gpu", args.uci_file, "ply1", 16, 8192, scratch / "ply1_fb.json", env={"CUDA_VISIBLE_DEVICES": "-1"}),
        "cpu_only_build": run_batch_case(cpu_exe, "cpu", args.uci_file, "ply1", 16, 8192, scratch / "ply1_cpuonly.json"),
    }
    p1_parity = assert_level_parity(ply1, "ply1")

    print("[STEP 5/6] Running Official SF19 100-game depth-1 subset (16 workers)...")
    sf19_res = run_official_sf19_subset(official_exe, args.uci_file, 100, 16, prep["valid_standard_games"])

    print("[STEP 6/6] Running bench 16 1 12 parity across hybrid, cpu, fallback, build-cpu...")
    bench_res = run_bench_parity(gpu_exe, cpu_exe)

    return {
        "metadata": {
            "gpu_exe": str(gpu_exe), "cpu_exe": str(cpu_exe), "official_exe": str(official_exe),
            "gpuinfo": gpuinfo_out.strip(),
            "gpu_idle_baseline": {"util_pct": idle_sample[0], "vram_mib": idle_sample[1]} if idle_sample else None,
        },
        "dataset": prep,
        "gpubench": gpubench_res,
        "ply0": ply0,
        "ply0_parity": p0_parity,
        "ply1": ply1,
        "ply1_parity": p1_parity,
        "official_sf19_100": sf19_res,
        "bench_parity": bench_res,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="All-2,218-game Stockfish GPU vs CPU benchmark")
    parser.add_argument("--pgn-dir", type=Path, default=DEFAULT_PGN_DIR)
    parser.add_argument("--uci-file", type=Path, default=DEFAULT_UCI_FILE)
    parser.add_argument("--gpu-exe", type=Path, default=Path("build/stockfish.exe"))
    parser.add_argument("--cpu-exe", type=Path, default=Path("build-cpu/stockfish.exe"))
    parser.add_argument("--official-exe", type=Path, default=Path("none repo/stockfish/stockfish-windows-x86-64-universal.exe"))
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_FILE)
    parser.add_argument("--chart-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prep-only", action="store_true")
    parser.add_argument("--charts-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.prep_only:
        prep = convert_all_pgns(args.pgn_dir, args.uci_file)
        print(f"[PREP] {prep['valid_standard_games']} games, {prep['total_plies']} plies -> {prep['uci_file']}")
        return 0
    if args.charts_only:
        data = json.loads(args.out_json.read_text(encoding="utf-8"))
        for p in generate_all_charts(data, args.chart_dir):
            print(f"[CHART] {p}")
        return 0
    results = run_all_benchmarks(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json}")
    for c in generate_all_charts(results, args.chart_dir):
        print(f"[CHART] {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
