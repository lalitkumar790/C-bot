"""CLI entrypoint for silicon-hound."""
from __future__ import annotations
import argparse
from pathlib import Path

from shound.agent import VerificationAgent
from shound.arena import RedBlueArena
from shound.brain import HeuristicBrain, RemoteSLMBrain, TernarySLMBrain
from shound.fuzzer import CoverageFuzzer
from shound.runners import IcarusRunner, PicoRV32Runner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="silicon-hound: autonomous RV32I/IMC microprocessor verification agent"
    )
    parser.add_argument("--steps", type=int, default=10, help="Number of autonomous agent cycles/rounds")
    parser.add_argument(
        "--fuzz",
        action="store_true",
        help="Run coverage-guided RV32IMC fuzzing (GNU as + QEMU oracle vs PicoRV32 IMC+stalls)",
    )
    parser.add_argument(
        "--target",
        choices=["toy", "picorv32"],
        default="toy",
        help="Target CPU RTL: 'toy' (rv32i_cpu.v) or 'picorv32' (real YosysHQ/picorv32 core)",
    )
    parser.add_argument(
        "--duel",
        action="store_true",
        help="Run Red vs. Blue autonomous arena (Red breaks RTL, Blue patches & verifies live)",
    )
    parser.add_argument(
        "--ternary-slm",
        action="store_true",
        help="Use the local C11/AVX2 BitNet b1.58 SLM (`SLMinferenceEngine`) as the planner brain",
    )
    parser.add_argument(
        "--bugs",
        nargs="*",
        default=["BUG_SLTU_SIGNED", "BUG_LOAD_USE", "BUG_BRANCH_FLUSH"],
        help="Intentional RTL bugs to compile into rv32i_cpu.v (toy target only)",
    )
    parser.add_argument("--clean", action="store_true", help="Compile clean RTL with no intentional bugs")
    parser.add_argument(
        "--slm-url",
        type=str,
        default="",
        help="Optional OpenAI-compatible local SLM endpoint (e.g. http://localhost:8080)",
    )
    parser.add_argument(
        "--stall-pct",
        type=int,
        default=0,
        help="Random mem_ready stall percentage (0-90) for picorv32 stress testing",
    )
    parser.add_argument("--slm-model", type=str, default="local-slm", help="Model name for --slm-url")
    parser.add_argument("--reports-dir", type=str, default="reports", help="Output directory for reports & dataset")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    defines = [] if args.clean else list(args.bugs)
    if args.ternary_slm:
        brain = TernarySLMBrain(
            cli_bin=str(root / "slm_engine" / "build" / "nano_ternary_cli"),
            model_path=str(root / "slm_engine" / "models" / "hound_planner_base3.tlm"),
        )
    elif args.slm_url:
        brain = RemoteSLMBrain(args.slm_url, model=args.slm_model)
    else:
        brain = HeuristicBrain()

    if args.fuzz:
        stall = args.stall_pct if args.stall_pct > 0 else 25
        print(f"Mode       : COVERAGE-GUIDED FUZZING (GNU as + QEMU oracle vs PicoRV32 RV32IMC, stall={stall}%)")
        print(f"Brain      : {brain.__class__.__name__}")
        print(f"Iterations : {args.steps}\n")
        fuzzer = CoverageFuzzer(
            root_dir=root,
            reports_dir=Path(args.reports_dir),
            brain=brain,
            stall_pct=stall,
        )
        fuzzer.run(iterations=args.steps, verbose=True)
        return

    if args.target == "picorv32":
        if args.duel:
            print("Note: --duel auto-patching is currently wired for --target toy. Running Red differential verification against real PicoRV32.\n")
        print(f"Target RTL : {root / 'third_party' / 'picorv32' / 'picorv32.v'} (YosysHQ/picorv32, RV32IM + RVFI, stall={args.stall_pct}%)")
        print(f"Brain      : {brain.__class__.__name__}")
        print(f"Steps      : {args.steps}\n")
        runner = PicoRV32Runner(root_dir=root, stall_pct=args.stall_pct)
        try:
            agent = VerificationAgent(runner=runner, brain=brain, reports_dir=Path(args.reports_dir))
            agent.run_campaign(steps=args.steps, verbose=True)
        finally:
            runner.close()
        return

    print(f"Target RTL : {root / 'rtl' / 'rv32i_cpu.v'}")
    print(f"Mode       : {'RED vs. BLUE DUEL' if args.duel else 'RED-ONLY VERIFICATION'}")
    print(f"Defines    : {defines or ['CLEAN (no bugs)']}")
    print(f"Brain      : {brain.__class__.__name__}")
    print(f"Steps      : {args.steps}\n")

    if args.duel:
        arena = RedBlueArena(
            source_rtl_dir=root / "rtl",
            reports_dir=Path(args.reports_dir),
            red_brain=brain,
            defines=defines,
        )
        arena.run_duel(rounds=args.steps, verbose=True)
        return

    runner = IcarusRunner(rtl_dir=root / "rtl", defines=defines)
    try:
        agent = VerificationAgent(runner=runner, brain=brain, reports_dir=Path(args.reports_dir))
        agent.run_campaign(steps=args.steps, verbose=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
