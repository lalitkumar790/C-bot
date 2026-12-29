"""Coverage-guided differential fuzzing engine using:
  - Real GNU RV32IMC assembler (`riscv64-unknown-elf-as`)
  - Industry-standard QEMU golden oracle (`qemu-riscv32`)
  - Real Verilog RTL (`PicoRV32IMCRunner`: RV32IMC + barrel shifter + 2-cycle ALU/cmp + random stalls)
  - Coverage-guided mutator (`RV32IMCMutator`) steered by our BitNet b1.58 SLM

Reports real engineering metrics:
  - Functional coverage % (bins hit / 49 RV32IMC universe)
  - Throughput (instructions/sec and tests/sec)
  - Corpus growth & unique minimized mismatches found
"""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from shound.brain import VerificationBrain
from shound.diff import compare_traces
from shound.gnu_asm import assemble_rv32imc
from shound.mutator import RV32IMCMutator
from shound.qemu_oracle import COVERAGE_UNIVERSE, run_qemu_oracle
from shound.runners.picorv32_imc_runner import PicoRV32IMCRunner


class CoverageFuzzer:
    def __init__(
        self,
        root_dir: Path,
        reports_dir: Path,
        brain: VerificationBrain,
        stall_pct: int = 25,
        seed: int = 2026,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.reports_dir = Path(reports_dir)
        self.brain = brain
        self.stall_pct = stall_pct
        self.mutator = RV32IMCMutator(seed=seed)
        self.runner = PicoRV32IMCRunner(root_dir=self.root_dir, stall_pct=stall_pct, seed=seed)
        self.coverage: Set[str] = set()
        self.mismatches: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []

    def run(self, iterations: int = 30, verbose: bool = True) -> Dict[str, Any]:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.runner.prepare()
        t_start = time.time()
        total_insns = 0
        asm_errors = 0
        universe = set(COVERAGE_UNIVERSE)

        try:
            for it in range(1, iterations + 1):
                uncovered = universe - self.coverage
                # Ask BitNet b1.58 SLM (or HeuristicBrain) which area to prioritize
                slm_action = self.brain.decide(
                    step=it,
                    coverage=self.coverage,
                    found_signatures=set(self.mismatches.keys()),
                    history=self.history[-5:],
                )
                mut_name, asm_lines = self.mutator.mutate(uncovered, slm_strategy=slm_action.strategy)

                try:
                    prog = assemble_rv32imc(asm_lines)
                except Exception as exc:
                    asm_errors += 1
                    if verbose:
                        print(f"[{it:03d}] {mut_name:<18} ASM_ERR: {exc}")
                    continue

                q_res = run_qemu_oracle(prog.elf_bytes, prog.text_bytes)
                if q_res.error:
                    if verbose:
                        print(f"[{it:03d}] {mut_name:<18} QEMU_ERR: {q_res.error}")
                    continue

                d_res = self.runner.run(prog.text_words, max_cycles=8000)
                total_insns += len(q_res.commits)

                new_cov = (q_res.coverage & universe) - self.coverage
                self.coverage.update(new_cov)
                added_to_corpus = self.mutator.record_if_interesting(asm_lines, new_cov, it)

                mm = compare_traces(q_res, d_res)
                cov_pct = 100.0 * len(self.coverage) / len(universe)

                if mm is not None:
                    sig = mm.signature()
                    if sig not in self.mismatches:
                        self.mismatches[sig] = {
                            "signature": sig,
                            "iteration": it,
                            "mutation": mut_name,
                            "asm": asm_lines,
                            "mismatch": mm.to_dict(),
                        }
                    status = f"MISMATCH({sig})"
                else:
                    status = "PASS"

                self.history.append({
                    "iter": it,
                    "mut": mut_name,
                    "slm": slm_action.strategy,
                    "insns": len(q_res.commits),
                    "new_cov": len(new_cov),
                    "cov_pct": round(cov_pct, 1),
                    "status": status,
                })

                if verbose:
                    corp_tag = "+CORPUS" if added_to_corpus else ""
                    print(
                        f"[{it:03d}] {mut_name:<18} insns={len(q_res.commits):>2} "
                        f"cov={len(self.coverage):>2}/{len(universe)} ({cov_pct:5.1f}%) "
                        f"{status:<12} {corp_tag}"
                    )
        finally:
            self.runner.close()

        elapsed = max(time.time() - t_start, 1e-6)
        summary = {
            "mode": "coverage-guided-fuzz",
            "oracle": "qemu-riscv32",
            "dut": self.runner.name,
            "stall_pct": self.stall_pct,
            "iterations": iterations,
            "asm_errors": asm_errors,
            "total_instructions_verified": total_insns,
            "throughput_insns_per_sec": round(total_insns / elapsed, 1),
            "throughput_tests_per_sec": round(iterations / elapsed, 2),
            "elapsed_sec": round(elapsed, 2),
            "coverage_bins_hit": len(self.coverage),
            "coverage_bins_total": len(universe),
            "functional_coverage_pct": round(100.0 * len(self.coverage) / len(universe), 1),
            "corpus_size": len(self.mutator.corpus),
            "unique_mismatches": len(self.mismatches),
            "uncovered_bins": sorted(universe - self.coverage),
            "mismatches": list(self.mismatches.values()),
        }
        out_path = self.reports_dir / "fuzz_report.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if verbose:
            print("\n=== COVERAGE-GUIDED FUZZING REPORT ===")
            print(f"Oracle / DUT         : qemu-riscv32  vs  {self.runner.name} (stall={self.stall_pct}%)")
            print(f"Functional coverage  : {len(self.coverage)}/{len(universe)} ({summary['functional_coverage_pct']}%)")
            print(f"Instructions verified: {total_insns} ({summary['throughput_insns_per_sec']} insn/s | {summary['throughput_tests_per_sec']} tests/s)")
            print(f"Evolving corpus size : {len(self.mutator.corpus)} seeds (asm_errors={asm_errors})")
            print(f"Unique mismatches    : {len(self.mismatches)}")
            print(f"Saved report         -> {out_path}")

        return summary
