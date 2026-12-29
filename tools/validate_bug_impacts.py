"""Controlled impact-validation suite for the 4 RV32I hardware bug classes.

Runs 4 realistic mini-programs (bounds check, auth guard branch, permission-flag load-use,
and constant-time sign-fill mask) against:
  1. Buggy RTL (each defect enabled individually in Icarus Verilog)
  2. Fixed/clean RTL (all defects disabled)
  3. Golden RV32I reference model

Shows concretely how a low-level CPU bug breaks real software invariants—and confirms the fix holds.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shound.asm import assemble
from shound.golden import run_golden
from shound.runners.iverilog_runner import IcarusRunner


def final_regs(res) -> Dict[int, int]:
    regs = {i: 0 for i in range(32)}
    for ev in res.commits:
        if ev.rd_we and ev.rd != 0:
            regs[ev.rd] = ev.val
    return regs


TESTS = [
    {
        "name": "1. Bounds-Check Bypass (SLTU_CMP)",
        "define": "BUG_SLTU_SIGNED",
        "check_reg": 3,  # 1 = erroneously allowed OOB index, 0 = properly blocked
        "expected": 0,
        "desc": "Checks if unsigned index 0xFFFFFFFF < buffer_len (16).",
        "asm": [
            "addi x1, x0, -1",   # user_index = 0xFFFFFFFF (4,294,967,295 unsigned!)
            "addi x2, x0, 16",   # buffer_len = 16
            "sltu x3, x1, x2",   # in_bounds = (user_index < buffer_len) -> MUST be 0
        ],
    },
    {
        "name": "2. Guard-Branch Skip (BRANCH_FLUSH)",
        "define": "BUG_BRANCH_FLUSH",
        "check_reg": 9,  # 0 = squashed (safe), 1 = forbidden instruction committed!
        "expected": 0,
        "desc": "If is_admin == 0, jumps to deny; next instruction sets privilege flag x9 = 1.",
        "asm": [
            "addi x1, x0, 0",       # is_admin = 0 (NOT authorized)
            "addi x9, x0, 0",       # privilege_granted = 0
            "beq  x1, x0, deny",    # if (!is_admin) goto deny
            "addi x9, x0, 1",       # FORBIDDEN path: grant_privilege()
            "deny: addi x8, x0, 0", # safe landing
        ],
    },
    {
        "name": "3. Stale Permission Flag (LOAD_USE)",
        "define": "BUG_LOAD_USE",
        "check_reg": 4,  # 0 = real memory value used (denied), 1 = stale register value used (allowed!)
        "expected": 0,
        "desc": "Loads is_allowed=0 from DMEM into x3 (which previously held 1) and immediately uses it.",
        "asm": [
            "addi x1, x0, 0",    # addr = 0
            "addi x2, x0, 0",    # memory[0] = 0 (ACCESS DENIED)
            "sw   x2, 0(x1)",    # store denied flag to memory
            "addi x3, x0, 1",    # leftover value 1 in x3 from earlier operation
            "lw   x3, 0(x1)",    # load real flag (0) into x3
            "addi x4, x3, 0",    # immediately read x3 (distance-1 consumer!)
        ],
    },
    {
        "name": "4. Sign-Extension / Crypto Mask (SRA_TERNARY)",
        "define": "BUG_SRA_TERNARY",
        "check_reg": 2,  # 0xFFFFFFFF = valid constant-time mask, 0x00000001 = broken mask!
        "expected": 0xFFFFFFFF,
        "desc": "Computes constant-time all-ones mask via (-1) >>> 31 (arithmetic right shift).",
        "asm": [
            "addi x1, x0, -1",   # x1 = 0xFFFFFFFF (negative secret/flag)
            "srai x2, x1, 31",   # mask = x1 >> 31 -> MUST be 0xFFFFFFFF (all 1s)
        ],
    },
]


def main() -> None:
    rtl_dir = ROOT / "rtl"
    print("=== SILICON-HOUND: HARDWARE BUG IMPACT VALIDATION SUITE ===\n")

    all_clean_pass = True
    all_buggy_repro = True

    clean_runner = IcarusRunner(rtl_dir=rtl_dir, defines=[])
    clean_runner.prepare()

    try:
        for t in TESTS:
            words = assemble(t["asm"], append_ebreak=True)
            g_regs = final_regs(run_golden(words))
            c_regs = final_regs(clean_runner.run(words))

            bug_runner = IcarusRunner(rtl_dir=rtl_dir, defines=[t["define"]])
            bug_runner.prepare()
            try:
                b_regs = final_regs(bug_runner.run(words))
            finally:
                bug_runner.close()

            r = t["check_reg"]
            exp = t["expected"]
            b_val = b_regs[r]
            c_val = c_regs[r]
            g_val = g_regs[r]

            repro_ok = (b_val != exp)
            clean_ok = (c_val == exp == g_val)
            all_buggy_repro = all_buggy_repro and repro_ok
            all_clean_pass = all_clean_pass and clean_ok

            print(f"{t['name']}")
            print(f"  Check       : {t['desc']}")
            print(f"  Golden (x{r}) : 0x{g_val:08x}  (expected)")
            print(f"  Buggy  (x{r}) : 0x{b_val:08x}  -> {'INVARIANT BROKEN (BUG REPRODUCED!)' if repro_ok else 'unexpected pass'}")
            print(f"  Fixed  (x{r}) : 0x{c_val:08x}  -> {'HOLD / SAFE' if clean_ok else 'FAIL'}\n")
    finally:
        clean_runner.close()

    print("=== SUMMARY ===")
    print(f"Buggy RTL reproduced all 4 failures : {all_buggy_repro}")
    print(f"Fixed RTL passed all 4 invariants   : {all_clean_pass}")
    if not (all_buggy_repro and all_clean_pass):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
