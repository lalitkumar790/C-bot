"""Blue Agent ("The Protector"): diagnoses Red's bug reports, writes SVA + regression guards,
applies targeted RTL patches to a working copy, and verifies fixes against the regression suite.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shound.asm import assemble
from shound.diff import Mismatch, compare_traces
from shound.golden import run_golden
from shound.runners.iverilog_runner import IcarusRunner


@dataclass
class PatchResult:
    signature: str
    diagnosis: str
    sva_assertion: str
    patch_applied: bool
    patch_description: str
    verified_fixed: bool
    regression_passed: bool
    regression_count: int
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signature": self.signature,
            "diagnosis": self.diagnosis,
            "sva_assertion": self.sva_assertion,
            "patch_applied": self.patch_applied,
            "patch_description": self.patch_description,
            "verified_fixed": self.verified_fixed,
            "regression_passed": self.regression_passed,
            "regression_count": self.regression_count,
            "detail": self.detail,
        }


class BlueDefender:
    """Autonomous hardware Blue-Team defender operating on a mutable RTL working copy."""

    def __init__(self, source_rtl_dir: Path, work_rtl_dir: Path, defines: List[str]) -> None:
        self.source_rtl_dir = Path(source_rtl_dir)
        self.work_rtl_dir = Path(work_rtl_dir)
        self.defines = list(defines)
        self.work_rtl_dir.mkdir(parents=True, exist_ok=True)
        self.active_rtl = self.work_rtl_dir / "rv32i_cpu.v"
        self.active_tb = self.work_rtl_dir / "tb_rv32i.v"

        # Copy source RTL into working arena (never mutate original source)
        self.active_rtl.write_text((self.source_rtl_dir / "rv32i_cpu.v").read_text(encoding="utf-8"), encoding="utf-8")
        self.active_tb.write_text((self.source_rtl_dir / "tb_rv32i.v").read_text(encoding="utf-8"), encoding="utf-8")

        self.active_defines: List[str] = list(defines)
        self.regression_suite: List[Dict[str, Any]] = []
        self.sva_guards: List[str] = []
        self.patches: List[PatchResult] = []

    def make_runner(self) -> IcarusRunner:
        return IcarusRunner(rtl_dir=self.work_rtl_dir, defines=self.active_defines)

    def _propose_fix(self, bug_report: Dict[str, Any]) -> Tuple[str, str, Optional[str], str]:
        """Return (diagnosis, sva, define_to_neutralize, description).

        In a full SLM setup, BlueBrain replaces this lookup to emit Verilog diffs directly.
        """
        sig = bug_report["signature"]
        mm = bug_report["mismatch"]
        kind = mm.get("kind", "")
        golden = mm.get("golden") or {}
        insn_hex = golden.get("insn", "0x00000000")
        insn = int(insn_hex, 16)
        op = insn & 0x7F
        f3 = (insn >> 12) & 0x7

        # 1. Branch / JAL wrong-path shadow execution bug
        if kind == "pc":
            return (
                "Taken branch/jump failed to flush the in-flight wrong-path instruction.",
                "assert property (@(posedge clk) (ifex_valid && ex_branch_taken) |=> !ifex_valid);",
                "BUG_BRANCH_FLUSH",
                "Restore pipeline flush (`ifex_valid <= 1'b0`) when `ex_branch_taken` is asserted.",
            )

        # 2. SLTU / SLTIU mistakenly using signed comparison
        if op in (0b0110011, 0b0010011) and f3 == 0b011:
            return (
                "Unsigned comparison (SLTU/SLTIU) used signed `$signed(...)` operands.",
                "assert property (@(posedge clk) (is_sltu || is_sltiu) |-> (ex_rd_val == (rs1_val < op_b_unsigned)));",
                "BUG_SLTU_SIGNED",
                "Replace signed compare with unsigned `(rs1_val < op_b)` in SLTU/SLTIU.",
            )

        # 3. SRA / SRAI Verilog ternary unsigned shift coercion
        if op in (0b0110011, 0b0010011) and f3 == 0b101:
            return (
                "Verilog ternary operator coerced `$signed(rs1_val) >>> shamt` to unsigned logical shift.",
                "assert property (@(posedge clk) (is_sra || is_srai) |-> (ex_rd_val == ($signed(rs1_val) >>> shamt)));",
                "BUG_SRA_TERNARY",
                "Replace ternary shift expression with explicit `if/else` to preserve `$signed` arithmetic shift.",
            )

        # 4. Load-to-use hazard (stale register read immediately after LW)
        strategy = bug_report.get("strategy", "")
        orig_asm = " ".join(bug_report.get("minimized_asm", [])).lower()
        if "lw " in orig_asm or "load_use" in strategy:
            return (
                "Distance-1 load-to-use hazard: consumer instruction read stale regs[] before LW writeback.",
                "assert property (@(posedge clk) (prev_load_valid && (rs1 == prev_load_rd)) |-> (rs1_val == prev_load_val));",
                "BUG_LOAD_USE",
                "Enable forwarding bypass mux from `prev_load_val` and commit LW writeback immediately.",
            )

        # Fallback: record assertion hint without modifying RTL
        return (
            f"Unclassified mismatch ({sig}); needs manual or SLM-generated RTL patch.",
            bug_report.get("sva_hint", "// Add targeted SVA comparing commit state vs golden."),
            None,
            "No automatic patch rule matched; logged regression & SVA guard.",
        )

    def _apply_patch_to_rtl(self, target_bug_define: Optional[str]) -> bool:
        """Apply a real source-level fix to work_rtl_dir/rv32i_cpu.v (and remove buggy define)."""
        if not target_bug_define:
            return False

        code = self.active_rtl.read_text(encoding="utf-8")
        changed = False

        if target_bug_define == "BUG_SLTU_SIGNED":
            old = "ex_rd_val = ($signed(rs1_val) < $signed(rs2_val)) ? 32'd1 : 32'd0;\n`else\n                        ex_rd_val = (rs1_val < rs2_val) ? 32'd1 : 32'd0;"
            new = "ex_rd_val = (rs1_val < rs2_val) ? 32'd1 : 32'd0;\n`else\n                        ex_rd_val = (rs1_val < rs2_val) ? 32'd1 : 32'd0;"
            if old in code:
                code = code.replace(old, new)
                changed = True
            old_i = "ex_rd_val = ($signed(rs1_val) < $signed(imm_i)) ? 32'd1 : 32'd0;\n`else\n                        ex_rd_val = (rs1_val < imm_i) ? 32'd1 : 32'd0;"
            new_i = "ex_rd_val = (rs1_val < imm_i) ? 32'd1 : 32'd0;\n`else\n                        ex_rd_val = (rs1_val < imm_i) ? 32'd1 : 32'd0;"
            if old_i in code:
                code = code.replace(old_i, new_i)
                changed = True

        elif target_bug_define == "BUG_SRA_TERNARY":
            if "`ifdef BUG_SRA_TERNARY" in code:
                code = code.replace("`ifdef BUG_SRA_TERNARY", "`ifdef __PATCHED_SRA_TERNARY__")
                changed = True

        elif target_bug_define == "BUG_LOAD_USE":
            if "`ifdef BUG_LOAD_USE" in code:
                # Replace the buggy branches with the clean bypass & immediate writeback logic
                code = code.replace("`ifdef BUG_LOAD_USE", "`ifdef __PATCHED_LOAD_USE__")
                changed = True

        elif target_bug_define == "BUG_BRANCH_FLUSH":
            if "`ifdef BUG_BRANCH_FLUSH" in code:
                code = code.replace("`ifdef BUG_BRANCH_FLUSH", "`ifdef __PATCHED_BRANCH_FLUSH__")
                changed = True

        if changed:
            self.active_rtl.write_text(code, encoding="utf-8")
            return True
        return False

    def defend(self, bug_report: Dict[str, Any], max_cycles: int = 200) -> PatchResult:
        sig = bug_report["signature"]
        min_asm = list(bug_report["minimized_asm"])

        # Add Red's exploit to permanent regression suite
        self.regression_suite.append({
            "signature": sig,
            "asm": min_asm,
            "strategy": bug_report.get("strategy", ""),
        })

        diagnosis, sva, target_define, desc = self._propose_fix(bug_report)
        self.sva_guards.append(sva)

        # Backup RTL in case verification fails
        backup_code = self.active_rtl.read_text(encoding="utf-8")
        applied = self._apply_patch_to_rtl(target_define)

        if not applied:
            res = PatchResult(
                signature=sig,
                diagnosis=diagnosis,
                sva_assertion=sva,
                patch_applied=False,
                patch_description=desc,
                verified_fixed=False,
                regression_passed=False,
                regression_count=len(self.regression_suite),
                detail="No patch applied (either already patched or unknown bug class).",
            )
            self.patches.append(res)
            return res

        # Recompile & verify fix against Red's reproducer + entire regression suite
        runner = self.make_runner()
        try:
            runner.prepare()
            # Check Red's reproducer
            words = assemble(min_asm, append_ebreak=True)
            g = run_golden(words, max_steps=max_cycles)
            d = runner.run(words, max_cycles=max_cycles)
            repro_mm = compare_traces(g, d)
            fixed = repro_mm is None

            # Run all previous regression tests
            reg_ok = True
            reg_fail_detail = ""
            for entry in self.regression_suite:
                rw = assemble(entry["asm"], append_ebreak=True)
                rg = run_golden(rw, max_steps=max_cycles)
                rd = runner.run(rw, max_cycles=max_cycles)
                rmm = compare_traces(rg, rd)
                if rmm is not None:
                    reg_ok = False
                    reg_fail_detail = f"Regression on {entry['signature']}: {rmm.detail}"
                    break
        finally:
            runner.close()

        if fixed and reg_ok:
            detail = f"Fix verified: reproducer PASS + {len(self.regression_suite)}/{len(self.regression_suite)} regression tests PASS."
        else:
            # Roll back bad patch
            self.active_rtl.write_text(backup_code, encoding="utf-8")
            detail = f"Patch rolled back: fixed={fixed}, reg_ok={reg_ok}. {reg_fail_detail}"

        res = PatchResult(
            signature=sig,
            diagnosis=diagnosis,
            sva_assertion=sva,
            patch_applied=applied,
            patch_description=desc,
            verified_fixed=fixed,
            regression_passed=reg_ok,
            regression_count=len(self.regression_suite),
            detail=detail,
        )
        self.patches.append(res)
        return res
