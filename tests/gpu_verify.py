#!/usr/bin/env python3
"""Automated end-to-end verification suite for CUDA-enabled Stockfish."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable


KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10"
CHESS960_FEN = "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1"
EXPECTED_GPUMODE = (
    "option name GPUMode type combo default hybrid "
    "var persistent var batch var cpu"
)
EXPECTED_FALLBACK_GPUMODE = (
    "option name GPUMode type combo default cpu "
    "var hybrid var persistent var batch"
)
EXPECTED_BENCH_NODES = 1539078
NO_GPU_ENV = {"CUDA_VISIBLE_DEVICES": "-1"}
EDGE_CASE_FENS: list[tuple[str, bool, str]] = [
    ("promo_white", False, "1k6/3P4/8/8/8/8/4p3/4K3 w - - 0 1"),
    ("promo_under", False, "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1"),
    ("ep_white_d6", False, "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"),
    ("ep_black_e3", False, "rnbqkbnr/pppp1ppp/8/8/4pP2/8/PPPP2PP/RNBQKBNR b KQkq f3 0 2"),
    ("castle_partial", False, "r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13"),
    ("castle_none_kq", False, "8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4 w - - 0 1"),
    ("king_mirror_a_d", False, "2kr3r/ppp2ppp/2n1b3/3q4/3P4/2N2N2/PPP2PPP/R2Q1RK1 b - - 12 12"),
    ("endgame_kqr", False, "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11"),
    ("endgame_kbn", False, "4k3/8/8/3b4/4N3/8/8/2K5 w - - 45 60"),
    ("endgame_r50_90", False, "8/8/3k4/3b4/8/3N4/3K4/8 w - - 90 100"),
    ("threats_dense", False, "k7/2n1n3/1nbNbn2/2NbRBn1/1nbRQR2/2NBRBN1/3N1N2/7K w - - 0 1"),
    ("chess960_mid", True, "bb1n1rkr/ppp1Q1pp/3n1p2/3p4/3P4/6Pq/PPP1PP1P/BB1NNRKR w HFhf - 0 5"),
]
SAMPLE_GAMES = [
    "sample_1\te2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
    "sample_2\td2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 h7h6 g5h4 b7b6 c4d5 f6d5",
    "sample_3\tc2c4 e7e5 b1c3 g8f6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 g1f3 b8c6 e1g1 f8e7 d2d3 e8g8",
]


def make_env(overrides: dict[str, str] | None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(overrides or {})
    return env


def run_uci_batch(
    exe: Path,
    commands: list[str],
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
) -> str:
    """Run synchronous UCI commands followed by quit and return stdout+stderr."""
    payload = "\n".join([*commands, "quit"]) + "\n"
    proc = subprocess.run(
        [str(exe)],
        input=payload,
        text=True,
        capture_output=True,
        cwd=str(exe.parent),
        env=make_env(env),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Exit code {proc.returncode}: {proc.stderr.strip()}")
    return proc.stdout + proc.stderr


def run_uci_search(
    exe: Path,
    setup_cmds: list[str],
    go_cmd: str,
    timeout: float = 90.0,
    env: dict[str, str] | None = None,
) -> str:
    """Run an interactive UCI search until bestmove arrives, then quit cleanly."""
    proc = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(exe.parent),
        env=make_env(env),
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    lines: list[str] = []
    try:
        for cmd in [*setup_cmds, "isready"]:
            proc.stdin.write(cmd + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            lines.append(line.rstrip("\r\n"))
            if lines[-1] == "readyok":
                break
        proc.stdin.write(go_cmd + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            lines.append(line.rstrip("\r\n"))
            if lines[-1].startswith("bestmove "):
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.stdin.close()
        rc = proc.wait(timeout=timeout)
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if rc != 0:
        raise RuntimeError(f"Non-zero exit code {rc} during search")
    return "\n".join(lines)


def parse_eval_scores(output: str) -> tuple[str, str]:
    """Extract internal NNUE score and final white evaluation from eval output."""
    nnue_m = re.search(r"NNUE evaluation\s+([+-]?\d+)\s+\(side to move", output)
    final_m = re.search(r"Final evaluation\s+([+-]?\d+\.\d+)\s+\(white side\)", output)
    if not nnue_m or not final_m:
        raise AssertionError(f"Could not parse eval scores from:\n{output}")
    return nnue_m.group(1), final_m.group(1)


def extract_bestmove(output: str) -> str:
    """Extract and validate bestmove token from search output."""
    m = re.search(r"^bestmove\s+(\S+)", output, flags=re.MULTILINE)
    if not m or m.group(1) in {"(none)", "0000"}:
        raise AssertionError(f"Missing or invalid bestmove in:\n{output}")
    return m.group(1)


def parse_bench_nodes(output: str) -> int:
    m = re.search(r"Nodes searched\s*:\s*(\d+)", output)
    if not m:
        raise AssertionError(f"Could not parse bench nodes from:\n{output}")
    return int(m.group(1))


def parse_perft_nodes(output: str) -> int:
    m = re.search(r"Nodes searched:\s*(\d+)", output)
    if not m:
        raise AssertionError(f"Could not parse perft nodes from:\n{output}")
    return int(m.group(1))


def test_perft_verification(exe: Path) -> str:
    cases = [
        ("startpos", "position startpos", "go perft 4", 197281),
        ("kiwipete", f"position fen {KIWIPETE_FEN}", "go perft 3", 97862),
    ]
    details: list[str] = []
    for label, pos_cmd, perft_cmd, expected in cases:
        for mode in ("cpu", "hybrid"):
            out = run_uci_batch(exe, [f"setoption name GPUMode value {mode}", pos_cmd, perft_cmd])
            nodes = parse_perft_nodes(out)
            if nodes != expected:
                raise AssertionError(f"Perft mismatch on {label}/{mode}: got {nodes}, expected {expected}")
        details.append(f"{label}={expected}")
    return ", ".join(details) + " identical under cpu/hybrid"


def test_edge_case_parity(exe: Path) -> str:
    cases = [*EDGE_CASE_FENS, ("chess960_start", True, CHESS960_FEN)]
    for label, is960, fen in cases:
        is960_str = "true" if is960 else "false"
        pos_cmd = f"position fen {fen}"
        results: dict[str, tuple[str, str]] = {}
        for mode in ("cpu", "hybrid", "persistent", "batch"):
            cmds = [f"setoption name UCI_Chess960 value {is960_str}", f"setoption name GPUMode value {mode}", "isready", pos_cmd, "eval"]
            results[mode] = parse_eval_scores(run_uci_batch(exe, cmds))
        fb_cmds = [f"setoption name UCI_Chess960 value {is960_str}", "isready", pos_cmd, "eval"]
        results["fallback"] = parse_eval_scores(run_uci_batch(exe, fb_cmds, env=NO_GPU_ENV))
        if len(set(results.values())) != 1:
            ref_raw = int(results["cpu"][0])
            max_diff = max(abs(int(v[0]) - ref_raw) for v in results.values())
            raise AssertionError(f"Edge-case parity mismatch on {label} (max_diff={max_diff}): {results}")
    return f"{len(cases)}/{len(cases)} edge-case FENs (0 unit diff across cpu/hybrid/persistent/batch/fallback)"


def parse_batch_analyze(output: str) -> dict[str, str]:
    """Parse key metrics from batch_analyze stdout summary."""
    fields: dict[str, str] = {}
    for pat in (
        r"actual_mode=(\S+)",
        r"fallback_to_cpu=(\S+)",
        r"total_evals=(\d+)",
        r"blunders=(\d+)",
        r"mistakes=(\d+)",
        r"inaccuracies=(\d+)",
        r"total_cpl=(\d+)",
        r"checksum=(0x[0-9a-fA-F]+)",
    ):
        m = re.search(pat, output)
        if not m:
            raise AssertionError(f"Missing '{pat}' in batch_analyze output:\n{output}")
        key = pat.split("=")[0]
        fields[key] = m.group(1)
    return fields


def test_uci_options(exe: Path) -> str:
    out = run_uci_batch(exe, ["uci"])
    for expected in [
        "UseGPU",
        "GPUDevice",
        EXPECTED_GPUMODE,
        "option name GPUBatchSize type string default auto",
        "GPUHybridMinDepth",
        "GPUHybridMinChildren",
        "GPUHybridRefreshToGPU",
        "uciok",
    ]:
        if expected not in out:
            raise AssertionError(f"Missing '{expected}' in uci output")
    if "gpusearch" in out.lower():
        raise AssertionError("Obsolete gpusearch option still present in uci output")
    return "UseGPU, GPUDevice, GPUMode, GPUBatchSize=auto, GPUHybrid* options, uciok"


def test_hybrid_routing_and_telemetry(exe: Path) -> str:
    proc = subprocess.Popen(
        [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=str(exe.parent), bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    out_lines: list[str] = []
    for cmd in [
        "setoption name GPUMode value hybrid",
        "setoption name GPUHybridMinDepth value 4",
        "setoption name GPUHybridMinChildren value 12",
        "setoption name GPUHybridRefreshToGPU value true",
        "isready",
        "position startpos",
        "go depth 10",
    ]:
        proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    for line in proc.stdout:
        out_lines.append(line.rstrip("\r\n"))
        if out_lines[-1].startswith("bestmove "):
            break
    proc.stdin.write("gpuinfo\nquit\n")
    proc.stdin.flush()
    out_lines.extend(ln.rstrip("\r\n") for ln in proc.stdout)
    proc.wait(timeout=30.0)
    full = "\n".join(out_lines)
    m = re.search(
        r"Telemetry:\s*cpuEvals=(\d+),\s*gpuEvals=(\d+),\s*gpuRefreshEvals=(\d+),"
        r"\s*gpuBatches=(\d+),\s*cacheHits=(\d+),\s*cacheMisses=(\d+),\s*cacheHitRate=([\d.]+)%",
        full,
    )
    if not m:
        raise AssertionError(f"Missing hybrid telemetry line in gpuinfo:\n{full}")
    cpu_e, gpu_e, ref_e = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if cpu_e <= 0 or gpu_e <= 0:
        raise AssertionError(f"Expected non-zero cpuEvals & gpuEvals: {m.group(0)}")
    return f"cpuEvals={cpu_e}, gpuEvals={gpu_e}, gpuRefreshEvals={ref_e}, hitRate={m.group(7)}%"


def test_gpubatchsize_autotune(exe: Path) -> str:
    cmds = [
        "gpuinfo",
        "setoption name GPUBatchSize value 512", "gpuinfo",
        "setoption name GPUBatchSize value invalid", "gpuinfo",
        "setoption name GPUBatchSize value auto", "gpuinfo",
    ]
    out = run_uci_batch(exe, cmds, timeout=60.0)
    matches = re.findall(r"batchSize:\s*(\d+)\s*\((auto|manual)\)", out)
    if len(matches) != 4:
        raise AssertionError(f"Expected 4 batchSize entries, got {matches}\n{out}")
    if matches[0][1] != "auto" or matches[1] != ("512", "manual") or matches[2] != ("512", "manual") or matches[3][1] != "auto":
        raise AssertionError(f"Unexpected GPUBatchSize transitions: {matches}")
    return f"auto({matches[0][0]})->512(manual)->invalid rejected->auto({matches[3][0]})"


def test_compiler_metadata(exe: Path) -> str:
    out = run_uci_batch(exe, ["compiler"])
    if "CUDA" not in out:
        raise AssertionError(f"Missing CUDA metadata in compiler output:\n{out}")
    for line in out.splitlines():
        if "Compilation settings" in line:
            return line.strip()
    return "CUDA reported in compiler output"


def test_gpuinfo(exe: Path) -> str:
    out = run_uci_batch(exe, ["gpuinfo"])
    for token in ["NVIDIA", "sm_", "VRAM", "Network VRAM bytes", "Active GPU ready: yes"]:
        if token not in out:
            raise AssertionError(f"Missing '{token}' in gpuinfo output:\n{out}")
    summary = [l.strip() for l in out.splitlines() if "sm_" in l or "Network VRAM" in l]
    return " | ".join(summary)


def test_gpubench(exe: Path) -> str:
    out = run_uci_batch(exe, ["gpubench"], timeout=120.0)
    for token in [
        "mlp_max_err=0",
        "wmma_max_err=0",
        "full_max_err=0",
        "delta_max_err=0",
        "compact_max_err=0 (raw=0, scaled=0)",
        "Compact-4096",
        "Compact-8192",
        "WMMA-4096",
    ]:
        if token not in out:
            raise AssertionError(f"Expected bit-exact '{token}' in gpubench:\n{out}")
    lines = [
        "  " + l.strip()
        for l in out.splitlines()
        if l.startswith(("Accuracy", "Batch ", "Compact-", "WMMA-", "Delta "))
    ]
    return "\n" + "\n".join(lines)


def test_gpumode_switching(exe: Path) -> str:
    cmds = [
        "setoption name GPUMode value persistent", "gpuinfo",
        "setoption name GPUMode value batch", "gpuinfo",
        "setoption name GPUMode value cpu", "gpuinfo",
        "setoption name GPUMode value var", "gpuinfo",
        "setoption name GPUMode value invalid", "gpuinfo",
        "setoption name GPUMode value gpusearch", "gpuinfo",
        "setoption name GPUMode value hybrid", "gpuinfo",
    ]
    out = run_uci_batch(exe, cmds)
    modes = re.findall(r"mode:\s*(\w+)", out)
    expected = ["persistent", "batch", "cpu", "cpu", "cpu", "cpu", "hybrid"]
    if modes != expected:
        raise AssertionError(f"Mode sequence mismatch: got {modes}, expected {expected}")
    return "->".join(modes) + " (var/invalid/gpusearch rejected safely)"


def test_eval_parity(exe: Path) -> str:
    positions = [("startpos", "position startpos"), ("kiwipete", f"position fen {KIWIPETE_FEN}")]
    details: list[str] = []
    for label, pos_cmd in positions:
        results: dict[str, tuple[str, str]] = {}
        for mode in ("cpu", "hybrid", "persistent", "batch"):
            out = run_uci_batch(exe, [f"setoption name GPUMode value {mode}", "isready", pos_cmd, "eval"])
            results[mode] = parse_eval_scores(out)
        if len(set(results.values())) != 1:
            raise AssertionError(f"Eval mismatch on {label}: {results}")
        nnue_u, final_w = next(iter(results.values()))
        details.append(f"{label}={nnue_u}/{final_w}")
    return ", ".join(details) + " identical across cpu/hybrid/persistent/batch"


def test_batch_analyze_parity(exe: Path) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(SAMPLE_GAMES) + "\n")
        sample_path = Path(tmp.name)
    try:
        summary_parts: list[str] = []
        for level in ("ply0", "ply1"):
            parsed: dict[str, dict[str, str]] = {}
            for mode in ("gpu", "cpu", "cpu-fresh"):
                out = run_uci_batch(exe, [f"batch_analyze {mode} {sample_path} {level} 4 256"], timeout=60.0)
                parsed[mode] = parse_batch_analyze(out)
            keys = ("total_evals", "blunders", "mistakes", "inaccuracies", "total_cpl", "checksum")
            sigs = {tuple(parsed[m][k] for k in keys) for m in ("gpu", "cpu", "cpu-fresh")}
            if len(sigs) != 1:
                raise AssertionError(f"batch_analyze {level} parity mismatch: {parsed}")
            if parsed["gpu"]["actual_mode"] != "gpu" or parsed["gpu"]["fallback_to_cpu"] != "false":
                raise AssertionError(f"Expected active GPU execution on {level}: {parsed['gpu']}")
            summary_parts.append(f"{level}={parsed['gpu']['checksum']} ({parsed['gpu']['total_evals']} evals)")
        return ", ".join(summary_parts) + " identical across gpu/cpu/cpu-fresh"
    finally:
        sample_path.unlink(missing_ok=True)


def test_batch_analyze_pgn_epd_outputs(exe: Path) -> str:
    pgn_text = (
        '[Event "Sample 1"]\n[GameId "pgn_a"]\n[Variant "Standard"]\n\n'
        '1. e4 { [%clk 0:10:00] } 1... e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O?! '
        '(5. d3 d6 6. c3) 5... Be7 6. Re1 b5 7. Bb3 O-O 8. c3 d5 1-0\n\n'
        '[Event "Skipped Variant"]\n[Variant "Crazyhouse"]\n\n1. e4 e5 1-0\n'
    )
    epd_text = (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - id \"epd_start\";\n"
        f"{' '.join(KIWIPETE_FEN.split()[:4])} id \"epd_kiwi\";\n"
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        pgn_path, epd_path = tdir / "sample.pgn", tdir / "sample.epd"
        pgn_path.write_text(pgn_text, encoding="utf-8")
        epd_path.write_text(epd_text, encoding="utf-8")
        checks: list[str] = []
        for label, src in (("pgn", pgn_path), ("epd", epd_path)):
            jsonl_gpu, csv_gpu = tdir / f"{label}_gpu.jsonl", tdir / f"{label}_gpu.csv"
            out_g = run_uci_batch(exe, [f"batch_analyze gpu {src} ply1 4 256 {jsonl_gpu}"])
            out_c = run_uci_batch(exe, [f"batch_analyze cpu {src} ply1 4 256 {csv_gpu}"])
            pg, pc = parse_batch_analyze(out_g), parse_batch_analyze(out_c)
            if pg["checksum"] != pc["checksum"] or pg["total_evals"] != pc["total_evals"]:
                raise AssertionError(f"{label} GPU/CPU mismatch: gpu={pg} cpu={pc}")
            jlines = [json.loads(ln) for ln in jsonl_gpu.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(jlines) < 2 or jlines[-1].get("type") != "summary":
                raise AssertionError(f"Invalid JSONL output for {label}: {jlines}")
            with csv_gpu.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            expected_recs = 1 if label == "pgn" else 2
            if len(rows) != expected_recs or len(jlines) - 1 != expected_recs:
                raise AssertionError(f"Unexpected record count for {label}: jsonl={len(jlines)-1} csv={len(rows)}")
            checks.append(f"{label}={pg['checksum']} ({expected_recs} rec)")
        return ", ".join(checks) + " (JSONL/CSV valid & GPU==CPU)"


def test_search_standard_and_960(exe: Path) -> str:
    cases = [("startpos", "false", "position startpos"), ("chess960", "true", f"position fen {CHESS960_FEN}")]
    moves: list[str] = []
    for label, is960, pos_cmd in cases:
        for mode in ("hybrid", "persistent"):
            out = run_uci_search(
                exe,
                [f"setoption name UCI_Chess960 value {is960}", f"setoption name GPUMode value {mode}", pos_cmd],
                "go depth 12",
            )
            moves.append(f"{label}/{mode}={extract_bestmove(out)}")
    return ", ".join(moves)


def test_multithread_stress(exe: Path) -> str:
    moves: list[str] = []
    for mode in ("hybrid", "persistent"):
        out = run_uci_search(
            exe,
            ["setoption name Threads value 16", f"setoption name GPUMode value {mode}", "position startpos"],
            "go depth 12",
        )
        moves.append(f"Threads=16/{mode}={extract_bestmove(out)}")
    return ", ".join(moves)


def test_fallback_gpuinfo(exe: Path) -> str:
    out = run_uci_batch(exe, ["uci", "gpuinfo", "gpubench"], env=NO_GPU_ENV)
    for token in [
        "Active GPU ready: no (CPU fallback active)",
        "mode: cpu",
        EXPECTED_FALLBACK_GPUMODE,
        "option name UseGPU type check default false",
        "GPU benchmark skipped",
    ]:
        if token not in out:
            raise AssertionError(f"Missing '{token}' in no-GPU output:\n{out}")
    return "CUDA_VISIBLE_DEVICES=-1 -> CPU fallback active, UseGPU=false, GPUMode default cpu"


def test_fallback_eval_parity(exe: Path) -> str:
    details: list[str] = []
    for label, pos_cmd in [("startpos", "position startpos"), ("kiwipete", f"position fen {KIWIPETE_FEN}")]:
        ref = parse_eval_scores(run_uci_batch(exe, ["setoption name GPUMode value cpu", pos_cmd, "eval"]))
        fb = parse_eval_scores(run_uci_batch(exe, [pos_cmd, "eval"], env=NO_GPU_ENV))
        if ref != fb:
            raise AssertionError(f"Fallback eval mismatch on {label}: cpu={ref} fallback={fb}")
        details.append(f"{label}={fb[0]}/{fb[1]}")
    return ", ".join(details) + " identical to GPUMode=cpu"


def test_fallback_batch_analyze(exe: Path) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(SAMPLE_GAMES) + "\n")
        sample_path = Path(tmp.name)
    try:
        ref_out = run_uci_batch(exe, [f"batch_analyze cpu {sample_path} ply1 4 256"], timeout=60.0)
        fb_out = run_uci_batch(exe, [f"batch_analyze gpu {sample_path} ply1 4 256"], timeout=60.0, env=NO_GPU_ENV)
        ref = parse_batch_analyze(ref_out)
        fb = parse_batch_analyze(fb_out)
        if fb["actual_mode"] != "cpu" or fb["fallback_to_cpu"] != "true":
            raise AssertionError(f"Expected automatic CPU fallback, got: {fb}")
        if ref["checksum"] != fb["checksum"] or ref["total_cpl"] != fb["total_cpl"]:
            raise AssertionError(f"Fallback batch_analyze mismatch: ref={ref} fb={fb}")
        return f"batch_analyze gpu without GPU -> actual_mode=cpu, checksum={fb['checksum']}"
    finally:
        sample_path.unlink(missing_ok=True)


def test_fallback_bench(exe: Path) -> str:
    out = run_uci_batch(
        exe,
        ["setoption name GPUMode value hybrid", "bench 16 1 12"],
        timeout=240.0,
        env=NO_GPU_ENV,
    )
    nodes = parse_bench_nodes(out)
    if nodes != EXPECTED_BENCH_NODES:
        raise AssertionError(f"Fallback bench nodes {nodes} != {EXPECTED_BENCH_NODES}")
    return f"bench 16 1 12 = {nodes} nodes (exact)"


def main() -> int:
    exe = Path(sys.argv[1] if len(sys.argv) > 1 else "build/stockfish.exe").resolve()
    if not exe.is_file():
        print(f"[FAIL] Executable not found: {exe}")
        return 1

    print(f"[INFO] Running Stockfish CUDA verification suite on: {exe}")
    tests: list[tuple[str, Callable[[Path], str]]] = [
        ("UCI options registration", test_uci_options),
        ("Compiler CUDA metadata", test_compiler_metadata),
        ("GPU device & VRAM info", test_gpuinfo),
        ("GPU benchmark & Compact bit-exact accuracy", test_gpubench),
        ("GPUMode switching & rejection", test_gpumode_switching),
        ("GPUBatchSize auto-tune & validation", test_gpubatchsize_autotune),
        ("Hybrid routing thresholds & telemetry", test_hybrid_routing_and_telemetry),
        ("Eval parity across all modes", test_eval_parity),
        ("Edge-case FEN strict parity (13 FENs)", test_edge_case_parity),
        ("Perft verification (startpos & kiwipete)", test_perft_verification),
        ("Batch analyze GPU vs CPU checksum parity", test_batch_analyze_parity),
        ("Batch analyze PGN/EPD & JSONL/CSV outputs", test_batch_analyze_pgn_epd_outputs),
        ("Standard & Chess960 depth-12 search", test_search_standard_and_960),
        ("16-thread hybrid & persistent stress", test_multithread_stress),
        ("No-GPU fallback gpuinfo/uci/gpubench", test_fallback_gpuinfo),
        ("No-GPU fallback eval parity", test_fallback_eval_parity),
        ("No-GPU fallback batch_analyze gpu -> cpu", test_fallback_batch_analyze),
        ("No-GPU fallback bench node parity", test_fallback_bench),
    ]

    failures = 0
    for name, fn in tests:
        try:
            detail = fn(exe)
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")

    if failures == 0:
        print(f"[PASS] All {len(tests)}/{len(tests)} verification checks passed.")
        return 0
    print(f"[FAIL] {failures}/{len(tests)} verification check(s) failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
