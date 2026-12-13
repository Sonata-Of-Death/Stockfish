#!/usr/bin/env python3
"""Automated end-to-end verification suite for CUDA-enabled Stockfish."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable


STARTPOS = "startpos"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10"
CHESS960_FEN = "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1"
EXPECTED_GPUMODE = (
    "option name GPUMode type combo default hybrid "
    "var hybrid var persistent var batch var cpu"
)


def run_uci_batch(exe: Path, commands: list[str], timeout: float = 60.0) -> str:
    """Run synchronous UCI commands followed by quit and return stdout."""
    payload = "\n".join([*commands, "quit"]) + "\n"
    proc = subprocess.run(
        [str(exe)],
        input=payload,
        text=True,
        capture_output=True,
        cwd=str(exe.parent),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Exit code {proc.returncode}: {proc.stderr.strip()}")
    return proc.stdout


def run_uci_search(
    exe: Path, setup_cmds: list[str], go_cmd: str, timeout: float = 90.0
) -> str:
    """Run an interactive UCI search until bestmove arrives, then quit cleanly."""
    proc = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(exe.parent),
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


def test_uci_options(exe: Path) -> str:
    out = run_uci_batch(exe, ["uci"])
    for expected in ["UseGPU", "GPUDevice", EXPECTED_GPUMODE, "GPUBatchSize", "uciok"]:
        if expected not in out:
            raise AssertionError(f"Missing '{expected}' in uci output")
    return "UseGPU, GPUDevice, GPUMode (UCI-spec combo), GPUBatchSize, uciok"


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
    for token in ["mlp_max_err=0", "full_max_err=0", "delta_max_err=0"]:
        if token not in out:
            raise AssertionError(f"Expected bit-exact '{token}' in gpubench:\n{out}")
    lines = [
        "  " + l.strip()
        for l in out.splitlines()
        if l.startswith(("Accuracy", "Batch ", "Delta "))
    ]
    return "\n" + "\n".join(lines)


def test_gpumode_switching(exe: Path) -> str:
    cmds = [
        "setoption name GPUMode value persistent",
        "gpuinfo",
        "setoption name GPUMode value batch",
        "gpuinfo",
        "setoption name GPUMode value cpu",
        "gpuinfo",
        "setoption name GPUMode value var",
        "gpuinfo",
        "setoption name GPUMode value invalid",
        "gpuinfo",
        "setoption name GPUMode value hybrid",
        "gpuinfo",
    ]
    out = run_uci_batch(exe, cmds)
    modes = re.findall(r"mode:\s*(\w+)", out)
    expected = ["persistent", "batch", "cpu", "cpu", "cpu", "hybrid"]
    if modes != expected:
        raise AssertionError(f"Mode sequence mismatch: got {modes}, expected {expected}")
    return "->".join(modes) + " (var/invalid rejected safely)"


def test_eval_parity(exe: Path) -> str:
    positions = [
        ("startpos", "position startpos"),
        ("kiwipete", f"position fen {KIWIPETE_FEN}"),
    ]
    details: list[str] = []
    for label, pos_cmd in positions:
        results: dict[str, tuple[str, str]] = {}
        for mode in ("cpu", "hybrid", "persistent", "batch"):
            out = run_uci_batch(exe, [f"setoption name GPUMode value {mode}", "isready", pos_cmd, "eval"])
            results[mode] = parse_eval_scores(out)
        unique = set(results.values())
        if len(unique) != 1:
            raise AssertionError(f"Eval mismatch on {label}: {results}")
        nnue_u, final_w = next(iter(unique))
        details.append(f"{label}={nnue_u}/{final_w}")
    return ", ".join(details) + " identical across cpu/hybrid/persistent/batch"


def test_search_standard_and_960(exe: Path) -> str:
    cases = [
        ("startpos", "false", "position startpos"),
        ("chess960", "true", f"position fen {CHESS960_FEN}"),
    ]
    moves: list[str] = []
    for label, is960, pos_cmd in cases:
        for mode in ("hybrid", "persistent"):
            out = run_uci_search(
                exe,
                [
                    f"setoption name UCI_Chess960 value {is960}",
                    f"setoption name GPUMode value {mode}",
                    pos_cmd,
                ],
                "go depth 12",
            )
            bm = extract_bestmove(out)
            moves.append(f"{label}/{mode}={bm}")
    return ", ".join(moves)


def test_multithread_stress(exe: Path) -> str:
    moves: list[str] = []
    for mode in ("hybrid", "persistent"):
        out = run_uci_search(
            exe,
            [
                "setoption name Threads value 16",
                f"setoption name GPUMode value {mode}",
                "position startpos",
            ],
            "go depth 12",
        )
        bm = extract_bestmove(out)
        moves.append(f"Threads=16/{mode}={bm}")
    return ", ".join(moves)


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
        ("GPU benchmark & bit-exact accuracy", test_gpubench),
        ("GPUMode switching & rejection", test_gpumode_switching),
        ("Eval parity across all modes", test_eval_parity),
        ("Standard & Chess960 depth-12 search", test_search_standard_and_960),
        ("16-thread hybrid & persistent stress", test_multithread_stress),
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
