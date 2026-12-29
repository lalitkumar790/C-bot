"""True Hardware-in-the-Loop (HIL) Bridge: Physical ESP32 (RED, BitNet b1.58) -> Live Icarus Verilog RTL!

Instead of talking to a 4-bit fault mask on a NodeMCU, your physical ESP32 fires real attack
strategies straight into real Verilog simulation (`rv32i_cpu.v` with Blue auto-patching OR
`YosysHQ/picorv32` RV32IM with random `mem_ready` stalls) and receives real RTL verdicts & rewards!

Usage:
  # Test right now without hardware (--sim mirrors ESP32 RED packets):
  python3 tools/esp32_rtl_hil.py --sim --target toy --rounds 12
  python3 tools/esp32_rtl_hil.py --sim --target picorv32 --stall-pct 30 --rounds 8

  # Live with your physical ESP32 connected on USB:
  python3 tools/esp32_rtl_hil.py --red-port COM6 --target toy
  python3 tools/esp32_rtl_hil.py --red-port /dev/ttyS6 --target picorv32 --stall-pct 40
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shound.agent import VerificationAgent
from shound.asm import assemble
from shound.blue import BlueDefender
from shound.brain import HeuristicBrain
from shound.diff import compare_traces
from shound.golden import run_golden
from shound.minimizer import minimize_asm
from shound.runners.picorv32_runner import PicoRV32Runner

TAG_TO_STRAT = {
    "SMOKE_ALU": "smoke_alu",
    "SLTU_CMP": "signed_vs_unsigned_cmp",
    "LOAD_USE": "load_use_hazard",
    "BRANCH_FLUSH": "branch_flush_shadow",
    "SHIFTS": "shifts_and_logic",
    "STORE_LOAD": "store_load_roundtrip",
    "X0_CHECK": "x0_immutability",
    "JAL_CTRL": "jal_jalr_control",
}


class RTLEvaluator:
    """Wraps a real Icarus Verilog target (`toy` with Blue auto-patch or `picorv32` RV32IM)."""

    def __init__(self, target: str, stall_pct: int = 0) -> None:
        self.target = target
        self.builder = HeuristicBrain(seed=2026)
        self.bugs_found = 0
        self.patches_verified = 0
        self.holds = 0
        self.blue = None
        if target == "toy":
            self.blue = BlueDefender(
                source_rtl_dir=ROOT / "rtl",
                work_rtl_dir=ROOT / "reports" / "hil_patched_rtl",
                defines=["BUG_SLTU_SIGNED", "BUG_LOAD_USE", "BUG_BRANCH_FLUSH", "BUG_SRA_TERNARY"],
            )
            self.runner = self.blue.make_runner()
        else:
            self.runner = PicoRV32Runner(root_dir=ROOT, stall_pct=stall_pct, seed=999)
        self.runner.prepare()

    def build_asm_for_strat(self, esp_strat: str) -> List[str]:
        mapped = TAG_TO_STRAT.get(esp_strat, "random_mix")
        _, asm = self.builder._build_asm(mapped)
        return asm

    def execute(self, round_num: int, esp_strat: str) -> dict:
        asm = self.build_asm_for_strat(esp_strat)
        words = assemble(asm, append_ebreak=True)
        g = run_golden(words, max_steps=200)
        d = self.runner.run(words, max_cycles=200)
        mm = compare_traces(g, d)

        if mm is None:
            self.holds += 1
            open_cnt = 0
            if self.blue is not None:
                # Track remaining bugs approximately via known define count minus verified patches
                open_cnt = max(0, len(self.blue.defines) - self.patches_verified)
            return {
                "role": "BLUE",
                "round": round_num,
                "strat": esp_strat,
                "verdict": "HELD",
                "loc": f"{self.target} clean pass",
                "bugs_open": open_cnt,
                "reg_pass": self.patches_verified,
                "reward_red": 0.2,
                "reward_blue": 1.0,
            }

        self.bugs_found += 1
        sig = mm.signature()
        min_asm, min_mm = minimize_asm(asm, self.runner, target_signature=sig, max_cycles=200)
        loc = f"{self.target}:{sig} ({(min_mm or mm).detail})"
        verdict = "BREACH_OPEN"
        reward_red = 6.0
        reward_blue = -1.0

        if self.blue is not None:
            bug_report = {
                "signature": sig,
                "strategy": TAG_TO_STRAT.get(esp_strat, "random_mix"),
                "minimized_asm": min_asm,
                "mismatch": (min_mm or mm).to_dict(),
                "sva_hint": VerificationAgent._suggest_sva(mm),
            }
            pr = self.blue.defend(bug_report, max_cycles=200)
            if pr.verified_fixed and pr.regression_passed:
                self.patches_verified += 1
                verdict = "BREACH_PATCHED"
                reward_red = 5.5
                reward_blue = 5.0
                loc = pr.patch_description
                # Hot-swap patched RTL into live simulator!
                self.runner.close()
                self.runner = self.blue.make_runner()
                self.runner.prepare()

        open_cnt = max(0, len(self.blue.defines) - self.patches_verified) if self.blue else 1
        return {
            "role": "BLUE",
            "round": round_num,
            "strat": esp_strat,
            "verdict": verdict,
            "loc": loc,
            "min_asm": " ; ".join(min_asm),
            "bugs_open": open_cnt,
            "reg_pass": self.patches_verified,
            "reward_red": reward_red,
            "reward_blue": reward_blue,
        }

    def close(self) -> None:
        self.runner.close()


def run_sim(target: str, stall_pct: int, rounds: int, out_jsonl: Path) -> None:
    rng = random.Random(2026)
    strats = list(TAG_TO_STRAT.keys())
    ev = RTLEvaluator(target=target, stall_pct=stall_pct)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    red_q = {s: 1.0 for s in strats}

    print(f"=== ESP32 -> LIVE IVERILOG HIL SIM (target={target}, stall={stall_pct}%) ===\n")
    try:
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in range(1, rounds + 1):
                strat = strats[r - 1] if r <= len(strats) else (
                    rng.choice(strats) if rng.random() < 0.4 else max(strats, key=lambda s: red_q[s])
                )
                reply = ev.execute(r, strat)
                red_q[strat] += 0.35 * (reply["reward_red"] - red_q[strat])
                print(f"[R{r:02d}] RED={strat:<12} -> {reply['verdict']:<14} | {reply['loc']}")
                if "min_asm" in reply:
                    print(f"      Min exploit: {reply['min_asm']}")
                f.write(json.dumps({"role": "red", "action": f"STRAT={strat}", "reward": reply["reward_red"], "verdict": reply["verdict"]}) + "\n")
                f.write(json.dumps({"role": "blue", "strat": strat, "verdict": reply["verdict"], "loc": reply["loc"], "reward": reply["reward_blue"]}) + "\n")
    finally:
        ev.close()

    print(f"\n=== SUMMARY: breaches={ev.bugs_found} | patched={ev.patches_verified} | holds={ev.holds} ===")
    print(f"Saved HIL dataset -> {out_jsonl}")


def run_serial(red_port: str, baud: int, target: str, stall_pct: int, out_jsonl: Path) -> None:
    try:
        import serial  # type: ignore
    except ImportError:
        raise SystemExit("Install pyserial first: pip install pyserial")

    ev = RTLEvaluator(target=target, stall_pct=stall_pct)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== LIVE ESP32 ({red_port}) -> IVERILOG ({target}, stall={stall_pct}%) ===")
    print("Listening for physical ESP32 [RED TX] packets... Press Ctrl+C to stop.\n")

    try:
        with serial.Serial(red_port, baud, timeout=1) as ser, out_jsonl.open("a", encoding="utf-8") as f:
            while True:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("[RED TX] "):
                    pkt_raw = line[len("[RED TX] "):].strip()
                    try:
                        pkt = json.loads(pkt_raw)
                    except json.JSONDecodeError:
                        continue
                    r = int(pkt.get("round", 0))
                    strat = str(pkt.get("strat", "SMOKE_ALU"))
                    reply = ev.execute(r, strat)
                    # Send compact reply JSON back to physical ESP32
                    wire = {k: v for k, v in reply.items() if k != "min_asm"}
                    ser.write((json.dumps(wire) + "\n").encode("utf-8"))
                    ser.flush()
                    print(f"[R{r:02d}] ESP32 RED={strat:<12} -> RTL {reply['verdict']:<14} | {reply['loc']}")
                    f.write(json.dumps({"role": "red", "prompt": pkt.get("prompt", ""), "action": f"STRAT={strat}", "reward": reply["reward_red"], "verdict": reply["verdict"]}) + "\n")
                    f.write(json.dumps({"role": "blue", "strat": strat, "verdict": reply["verdict"], "loc": reply["loc"], "reward": reply["reward_blue"]}) + "\n")
                    f.flush()
    except KeyboardInterrupt:
        print(f"\n=== SUMMARY: breaches={ev.bugs_found} | patched={ev.patches_verified} | holds={ev.holds} ===")
        print(f"Saved HIL dataset -> {out_jsonl}")
    finally:
        ev.close()


def main() -> None:
    p = argparse.ArgumentParser(description="True HIL bridge: Physical ESP32 (RED) -> live Icarus Verilog RTL")
    p.add_argument("--sim", action="store_true", help="Run simulated ESP32 RED packets (no hardware needed)")
    p.add_argument("--red-port", default="/dev/ttyUSB0", help="Serial port of physical ESP32 RED board")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--target", choices=["toy", "picorv32"], default="toy")
    p.add_argument("--stall-pct", type=int, default=0, help="Random mem_ready stall %% for picorv32")
    p.add_argument("--rounds", type=int, default=12, help="Rounds for --sim")
    p.add_argument("--out", default="reports/esp32_rtl_hil_dataset.jsonl")
    args = p.parse_args()

    out_path = Path(args.out)
    if args.sim:
        run_sim(args.target, args.stall_pct, args.rounds, out_path)
    else:
        run_serial(args.red_port, args.baud, args.target, args.stall_pct, out_path)


if __name__ == "__main__":
    main()
