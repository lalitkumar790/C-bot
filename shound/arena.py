"""Red vs. Blue Autonomous Arena:
   Red ("The Breaker") attacks the live Verilog RTL to expose bugs and minimize reproducers.
   Blue ("The Protector") diagnoses each breach, patches a working RTL copy, writes SVA guards,
   and verifies the fix against the full accumulated regression suite.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from shound.agent import VerificationAgent
from shound.asm import assemble
from shound.blue import BlueDefender
from shound.brain import VerificationBrain
from shound.diff import compare_traces
from shound.golden import run_golden
from shound.minimizer import minimize_asm


class RedBlueArena:
    def __init__(
        self,
        source_rtl_dir: Path,
        reports_dir: Path,
        red_brain: VerificationBrain,
        defines: List[str],
        max_cycles: int = 200,
    ) -> None:
        self.source_rtl_dir = Path(source_rtl_dir)
        self.reports_dir = Path(reports_dir)
        self.work_rtl_dir = self.reports_dir / "patched_rtl"
        self.red_brain = red_brain
        self.defines = list(defines)
        self.max_cycles = max_cycles

        self.blue = BlueDefender(
            source_rtl_dir=self.source_rtl_dir,
            work_rtl_dir=self.work_rtl_dir,
            defines=self.defines,
        )
        self.coverage: Set[str] = set()
        self.red_bugs_found: List[Dict[str, Any]] = []
        self.known_signatures: Set[str] = set()
        self.history: List[Dict[str, Any]] = []

    def run_duel(self, rounds: int = 10, verbose: bool = True) -> Dict[str, Any]:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = self.reports_dir / "duel_dataset.jsonl"

        red_wins = 0
        blue_saves = 0
        blue_holds = 0

        runner = self.blue.make_runner()
        runner.prepare()

        try:
            with open(dataset_path, "w", encoding="utf-8") as ds_f:
                for step in range(1, rounds + 1):
                    action = self.red_brain.decide(
                        step=step,
                        coverage=self.coverage,
                        found_signatures=self.known_signatures,
                        history=self.history,
                    )
                    try:
                        words = assemble(action.asm, append_ebreak=True)
                    except Exception as exc:
                        if verbose:
                            print(f"[R{step:02d}] RED  {action.strategy:<24} ASM_ERROR: {exc}")
                        continue

                    golden_res = run_golden(words, max_steps=self.max_cycles)
                    dut_res = runner.run(words, max_cycles=self.max_cycles)

                    new_cov = golden_res.coverage - self.coverage
                    self.coverage.update(new_cov)

                    mm = compare_traces(golden_res, dut_res)

                    if mm is None:
                        blue_holds += 1
                        reward_red = round(0.1 + 0.5 * len(new_cov), 2)
                        rec = {
                            "round": step,
                            "role": "red",
                            "strategy": action.strategy,
                            "status": "HELD",
                            "new_coverage": len(new_cov),
                            "reward": reward_red,
                        }
                        self.history.append(rec)
                        ds_f.write(json.dumps({"role": "red", "prompt": action.prompt, "tool_call": action.to_tool_call(), "reward": reward_red, "outcome": "HELD"}) + "\n")
                        if verbose:
                            print(f"[R{step:02d}] RED  {action.strategy:<24} -> BLUE HELD (+{len(new_cov)}cov)")
                        continue

                    # RED broke the chip!
                    red_wins += 1
                    sig = mm.signature()
                    self.known_signatures.add(sig)
                    min_asm, min_mm = minimize_asm(action.asm, runner, target_signature=sig, max_cycles=self.max_cycles)
                    bug_report = {
                        "signature": sig,
                        "strategy": action.strategy,
                        "rationale": action.rationale,
                        "found_at_round": step,
                        "original_asm": action.asm,
                        "minimized_asm": min_asm,
                        "mismatch": (min_mm or mm).to_dict(),
                        "sva_hint": VerificationAgent._suggest_sva(mm),
                    }
                    self.red_bugs_found.append(bug_report)
                    reward_red = round(5.0 + 0.5 * len(new_cov), 2)
                    ds_f.write(json.dumps({"role": "red", "prompt": action.prompt, "tool_call": action.to_tool_call(), "reward": reward_red, "outcome": "BREACH", "bug_signature": sig}) + "\n")

                    if verbose:
                        print(f"[R{step:02d}] RED  {action.strategy:<24} -> BREACH! {sig}")
                        print(f"      Min exploit : {' ; '.join(min_asm)}")

                    # BLUE immediately responds: diagnose, patch, write SVA, re-verify!
                    patch_res = self.blue.defend(bug_report, max_cycles=self.max_cycles)
                    reward_blue = 5.0 if (patch_res.verified_fixed and patch_res.regression_passed) else -1.0
                    ds_f.write(json.dumps({
                        "role": "blue",
                        "bug_signature": sig,
                        "diagnosis": patch_res.diagnosis,
                        "sva_assertion": patch_res.sva_assertion,
                        "patch_description": patch_res.patch_description,
                        "reward": reward_blue,
                        "outcome": "PATCHED" if reward_blue > 0 else "UNPATCHED",
                    }) + "\n")

                    if patch_res.verified_fixed and patch_res.regression_passed:
                        blue_saves += 1
                        if verbose:
                            print(f"      BLUE PATCH  : {patch_res.patch_description}")
                            print(f"      BLUE VERIFY : {patch_res.detail}")
                        # Hot-swap runner to the newly patched RTL for all remaining rounds!
                        runner.close()
                        runner = self.blue.make_runner()
                        runner.prepare()
                    else:
                        if verbose:
                            print(f"      BLUE ALERT  : {patch_res.detail}")

                    self.history.append({
                        "round": step,
                        "strategy": action.strategy,
                        "status": "BREACH_AND_PATCHED" if reward_blue > 0 else "BREACH_OPEN",
                        "bug_signature": sig,
                        "new_coverage": len(new_cov),
                    })
        finally:
            runner.close()

        # Save SVA guard file & regression suite
        sva_path = self.reports_dir / "blue_assertions.sv"
        sva_path.write_text("// Auto-generated by silicon-hound BlueDefender\n" + "\n".join(self.blue.sva_guards) + "\n", encoding="utf-8")

        reg_path = self.reports_dir / "regression_suite.json"
        reg_path.write_text(json.dumps(self.blue.regression_suite, indent=2), encoding="utf-8")

        summary = {
            "mode": "red-vs-blue",
            "rounds": rounds,
            "initial_defines": self.defines,
            "total_coverage_points": len(self.coverage),
            "red_breaches": red_wins,
            "blue_patches_verified": blue_saves,
            "blue_holds": blue_holds,
            "open_bugs": red_wins - blue_saves,
            "patched_rtl_path": str(self.blue.active_rtl),
            "sva_guards_path": str(sva_path),
            "regression_suite_path": str(reg_path),
            "duel_dataset_path": str(dataset_path),
            "patches": [p.to_dict() for p in self.blue.patches],
        }
        report_path = self.reports_dir / "duel_report.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if verbose:
            print("\n=== RED vs. BLUE SCOREBOARD ===")
            print(f"Rounds played        : {rounds}")
            print(f"Coverage points      : {len(self.coverage)}")
            print(f"RED breaches found   : {red_wins}")
            print(f"BLUE patches verified: {blue_saves}")
            print(f"BLUE holds (clean)   : {blue_holds}")
            print(f"Remaining open bugs  : {red_wins - blue_saves}")
            print(f"\nPatched RTL   -> {self.blue.active_rtl}")
            print(f"SVA guards    -> {sva_path}")
            print(f"Regressions   -> {reg_path}")
            print(f"Duel report   -> {report_path}")
            print(f"SLM dataset   -> {dataset_path}")

        return summary
