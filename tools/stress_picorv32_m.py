"""Stress-test real YosysHQ/picorv32 RV32M (MUL/DIV/REM) + random mem_ready stalls.

Covers hard architectural edge cases:
  - MUL, MULH, MULHSU, MULHU with negative / max-unsigned / INT_MIN operands
  - DIV / DIVU / REM / REMU by zero (RISC-V spec mandates -1 or dividend)
  - Signed overflow INT_MIN / -1 and INT_MIN % -1 (spec mandates INT_MIN and 0)
  - Back-to-back mixed RV32IM + memory ops under 40% random mem_ready backpressure stalls
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shound.asm import assemble
from shound.diff import compare_traces
from shound.golden import run_golden
from shound.runners.picorv32_runner import PicoRV32Runner

CASES = [
    ("mul_signed_unsigned_high", [
        "addi x1, x0, -7",
        "addi x2, x0, 6",
        "mul    x3, x1, x2",
        "mulh   x4, x1, x2",
        "mulhsu x5, x1, x2",
        "mulhu  x6, x1, x2",
        "addi x7, x0, -1",
        "mulhu  x8, x7, x7",
        "mulh   x9, x7, x7",
        "mulhsu x10, x7, x7",
    ]),
    ("div_rem_by_zero", [
        "addi x1, x0, -123",
        "addi x2, x0, 0",
        "div  x3, x1, x2",   # -1 (0xFFFFFFFF)
        "divu x4, x1, x2",   # 0xFFFFFFFF
        "rem  x5, x1, x2",   # -123
        "remu x6, x1, x2",   # -123 (unsigned)
    ]),
    ("div_rem_int_min_overflow", [
        "lui  x1, 0x80000",  # INT_MIN = 0x80000000
        "addi x2, x0, -1",
        "div  x3, x1, x2",   # MUST be 0x80000000
        "rem  x4, x1, x2",   # MUST be 0
        "divu x5, x1, x2",   # unsigned: 0
        "remu x6, x1, x2",   # unsigned: 0x80000000
    ]),
    ("div_rem_trunc_toward_zero", [
        "addi x1, x0, -17",
        "addi x2, x0, 5",
        "div  x3, x1, x2",   # -3
        "rem  x4, x1, x2",   # -2
        "addi x5, x0, 17",
        "addi x6, x0, -5",
        "div  x7, x5, x6",   # -3
        "rem  x8, x5, x6",   # +2
        "div  x9, x1, x6",   # +3
        "rem  x10, x1, x6",  # -2
    ]),
    ("mul_div_with_mem_and_branch", [
        "addi x1, x0, 19",
        "addi x2, x0, -11",
        "mul  x3, x1, x2",
        "sw   x3, 0(x0)",
        "lw   x4, 0(x0)",
        "div  x5, x4, x2",
        "bne  x5, x1, fail",
        "addi x6, x0, 1",
        "jal  x0, end",
        "fail: addi x6, x0, 99",
        "end: rem x7, x4, x1",
    ]),
]


def main() -> None:
    stall_levels = [0, 40]
    total = 0
    passed = 0
    bugs = []

    print("=== PICORV32 RV32IM + RANDOM mem_ready STALL STRESS TEST ===\n")
    for stall_pct in stall_levels:
        runner = PicoRV32Runner(root_dir=ROOT, stall_pct=stall_pct, seed=1337 + stall_pct)
        runner.prepare()
        try:
            for name, asm in CASES:
                total += 1
                words = assemble(asm, append_ebreak=True)
                g = run_golden(words, max_steps=200)
                d = runner.run(words, max_cycles=200)
                mm = compare_traces(g, d)
                if mm is None:
                    passed += 1
                    print(f"[PASS] stall={stall_pct:2d}% | {name:<28} ({d.cycles:4d} cycles, {len(g.coverage):2d} cov)")
                else:
                    bugs.append((stall_pct, name, mm))
                    print(f"[FAIL] stall={stall_pct:2d}% | {name:<28} -> {mm.signature()} | {mm.detail}")
        finally:
            runner.close()

    print(f"\n=== SUMMARY: {passed}/{total} PASSED | {len(bugs)} MISMATCHES ===")
    if bugs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
