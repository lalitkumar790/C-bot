"""Autonomous Decepticon-style verification loop:
   plan -> generate -> execute -> diff -> minimize -> report + log SLM training dataset.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from shound.asm import assemble
from shound.brain import VerificationBrain
from shound.diff import Mismatch, compare_traces
from shound.golden import run_golden
from shound.minimizer import minimize_asm
from shound.runners.base import TargetRunner


class VerificationAgent:
    def __init__(
        self,
        runner: TargetRunner,
        brain: VerificationBrain,
        reports_dir: Path,
        max_cycles: int = 200,
    ) -> None:
        self.runner = runner
        self.brain = brain
        self.reports_dir = Path(reports_dir)
        self.max_cycles = max_cycles
        self.coverage: Set[str] = set()
        self.bugs: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []

    def run_campaign(self, steps: int = 10, verbose: bool = True) -> Dict[str, Any]:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = self.reports_dir / "slm_dataset.jsonl"
        self.runner.prepare()

        with open(dataset_path, "w", encoding="utf-8") as ds_f:
            for step in range(1, steps + 1):
                action = self.brain.decide(
                    step=step,
                    coverage=self.coverage,
                    found_signatures=set(self.bugs.keys()),
                    history=self.history,
                )

                # Assemble
                try:
                    words = assemble(action.asm, append_ebreak=True)
                except Exception as exc:
                    rec = {
                        "step": step,
                        "strategy": action.strategy,
                        "status": "assemble_error",
                        "error": str(exc),
                        "reward": -1.0,
                    }
                    self.history.append(rec)
                    ds_f.write(json.dumps({"prompt": action.prompt, "tool_call": action.to_tool_call(), "reward": -1.0, "outcome": "assemble_error"}) + "\n")
                    if verbose:
                        print(f"[{step:02d}] {action.strategy:<24} ASM_ERROR: {exc}")
                    continue

                # Execute Golden & DUT
                golden_res = run_golden(words, max_steps=self.max_cycles)
                dut_res = self.runner.run(words, max_cycles=self.max_cycles)

                new_cov = golden_res.coverage - self.coverage
                self.coverage.update(new_cov)

                mm = compare_traces(golden_res, dut_res)
                reward = 0.1 + 0.5 * len(new_cov)
                status = "PASS"
                bug_sig = None

                if mm is not None:
                    bug_sig = mm.signature()
                    is_new = bug_sig not in self.bugs
                    reward += 5.0 if is_new else 0.5
                    status = "NEW_BUG" if is_new else "KNOWN_BUG"

                    if is_new:
                        min_asm, min_mm = minimize_asm(
                            action.asm, self.runner, target_signature=bug_sig, max_cycles=self.max_cycles
                        )
                        bug_report = {
                            "signature": bug_sig,
                            "strategy": action.strategy,
                            "rationale": action.rationale,
                            "found_at_step": step,
                            "original_asm": action.asm,
                            "minimized_asm": min_asm,
                            "mismatch": (min_mm or mm).to_dict(),
                            "sva_hint": self._suggest_sva(mm),
                        }
                        self.bugs[bug_sig] = bug_report

                rec = {
                    "step": step,
                    "strategy": action.strategy,
                    "status": status,
                    "new_coverage": len(new_cov),
                    "total_coverage": len(self.coverage),
                    "bug_signature": bug_sig,
                    "reward": round(reward, 2),
                }
                self.history.append(rec)

                # Write training record for SFT / RLVR fine-tuning of your SLM
                ds_f.write(
                    json.dumps({
                        "prompt": action.prompt,
                        "tool_call": action.to_tool_call(),
                        "reward": round(reward, 2),
                        "outcome": status,
                        "new_coverage": sorted(new_cov),
                        "bug_signature": bug_sig,
                    })
                    + "\n"
                )

                if verbose:
                    cov_tag = f"+{len(new_cov)}cov" if new_cov else "+0cov"
                    extra = f" -> {bug_sig} ({mm.detail})" if mm else ""
                    print(
                        f"[{step:02d}] {action.strategy:<24} {status:<10} {cov_tag:<7} "
                        f"reward={reward:>4.1f}{extra}"
                    )

        summary = {
            "runner": self.runner.name,
            "steps": steps,
            "total_coverage_points": len(self.coverage),
            "coverage_points": sorted(self.coverage),
            "unique_bugs_found": len(self.bugs),
            "bugs": list(self.bugs.values()),
            "dataset_path": str(dataset_path),
        }
        report_path = self.reports_dir / "latest_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if verbose:
            print("\n=== SUMMARY ===")
            print(f"Runner            : {self.runner.name}")
            print(f"Coverage points   : {len(self.coverage)}")
            print(f"Unique bugs found : {len(self.bugs)}")
            for sig, b in self.bugs.items():
                print(f"\n  [BUG] {sig}")
                print(f"    Strategy : {b['strategy']}")
                print(f"    Detail   : {b['mismatch']['detail']}")
                print(f"    Min ASM  : {' ; '.join(b['minimized_asm'])}")
                print(f"    SVA hint : {b['sva_hint']}")
            print(f"\nSaved report  -> {report_path}")
            print(f"Saved dataset -> {dataset_path}")

        return summary

    @staticmethod
    def _suggest_sva(mm: Mismatch) -> str:
        """Simple Blue-team / defensive assertion hint generated from the mismatch."""
        if mm.kind == "pc":
            return "assert property (@(posedge clk) (ifex_valid && ex_branch_taken) |=> !ifex_valid);"
        if mm.golden:
            op = mm.golden.insn & 0x7F
            f3 = (mm.golden.insn >> 12) & 0x7
            if op in (0b0110011, 0b0010011) and f3 == 0b011:
                return "assert property (@(posedge clk) (is_sltu || is_sltiu) |-> (ex_rd_val == (rs1_val < op_b_unsigned)));"
        if mm.kind == "val":
            return "assert property (@(posedge clk) (prev_load_valid && (rs1 == prev_load_rd)) |-> (rs1_val == prev_load_val));"
        return "// Add targeted assertion comparing DUT commit state against golden ISA reference."
