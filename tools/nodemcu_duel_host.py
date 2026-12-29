"""Host bridge & live scoreboard for two NodeMCU boards playing Red vs. Blue.

Modes:
  1. Live dual-USB monitor (reads both NodeMCUs' USB Serial logs, saves TRAIN_JSONL to disk):
       python3 tools/nodemcu_duel_host.py --red-port /dev/ttyUSB0 --blue-port /dev/ttyUSB1

  2. Protocol & mutual-training simulator (test right now with NO hardware attached!):
       python3 tools/nodemcu_duel_host.py --sim --rounds 16
"""
from __future__ import annotations
import argparse
import json
import random
import threading
import time
from pathlib import Path

STRATS = [
    "SMOKE_ALU",
    "SLTU_CMP",
    "LOAD_USE",
    "BRANCH_FLUSH",
    "SHIFTS",
    "STORE_LOAD",
    "X0_CHECK",
    "JAL_CTRL",
]
STRAT_PROMPTS = {
    "SMOKE_ALU": "start campaign smoke alu test on rv32i",
    "SLTU_CMP": "missing sltu sign edge case on rv32i",
    "LOAD_USE": "missing load use hazard on rv32i",
    "BRANCH_FLUSH": "missing branch taken flush on rv32i",
    "SHIFTS": "missing srai arithmetic shift on rv32i",
    "STORE_LOAD": "missing sw lw roundtrip on rv32i",
    "X0_CHECK": "check x0 immutability zero on rv32i",
    "JAL_CTRL": "missing jal link jump on rv32i",
}


def run_sim(rounds: int, out_jsonl: Path) -> None:
    """Exact mirror of the C++ UART JSON protocol + online mutual learning in firmware/nodemcu_duel/src/main.cpp."""
    rng = random.Random(2026)
    red_q = {s: 1.0 for s in STRATS}
    blue_q = {s: 1.0 for s in STRATS}
    active_bugs = 0x0F  # bit0=SLTU, bit1=LOAD_USE, bit2=BRANCH_FLUSH, bit3=SHIFTS
    reg_mask = 0
    red_breaches = 0
    blue_saves = 0
    blue_holds = 0
    waves = 1

    bug_bits = {"SLTU_CMP": 0x01, "LOAD_USE": 0x02, "BRANCH_FLUSH": 0x04, "SHIFTS": 0x08}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print("=== DUAL NODEMCU PROTOCOL SIMULATOR (RED vs. BLUE) ===")
    print("Initial Blue fault mask: 0x0F (SLTU_CMP, LOAD_USE, BRANCH_FLUSH, SHIFTS)\n")

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in range(1, rounds + 1):
            # RED chooses attack using online epsilon-greedy Q-table fed by Blue's rewards
            if rng.random() < 0.35:
                strat = rng.choice(STRATS)
            else:
                strat = max(STRATS, key=lambda s: red_q[s])

            red_pkt = {"role": "RED", "round": r, "strat": strat, "q": round(red_q[strat], 2)}
            print(f"[R{r:02d}] RED -> BLUE : {json.dumps(red_pkt)}")

            # BLUE runs attack against active DUT fault mask
            bit = bug_bits.get(strat, 0)
            breached = bool(bit and (active_bugs & bit))
            if breached:
                active_bugs &= ~bit
                reg_mask |= bit
                verdict = "BREACH_PATCHED"
                reward_red, reward_blue = 5.5, 5.0
                red_breaches += 1
                blue_saves += 1
            else:
                verdict = "HELD"
                reward_red, reward_blue = 0.2, 1.0
                blue_holds += 1

            # Both boards update their online learning scores from each other's result!
            alpha = 0.35
            red_q[strat] += alpha * (reward_red - red_q[strat])
            blue_q[strat] += alpha * (reward_blue - blue_q[strat])

            open_cnt = bin(active_bugs).count("1")
            reg_cnt = bin(reg_mask).count("1")
            blue_pkt = {
                "role": "BLUE",
                "round": r,
                "strat": strat,
                "verdict": verdict,
                "bugs_open": open_cnt,
                "reg_pass": reg_cnt,
                "reward_red": reward_red,
                "reward_blue": reward_blue,
            }
            print(f"      BLUE -> RED : {json.dumps(blue_pkt)}")
            print(f"      LEARNED Q   : red_Q[{strat}]={red_q[strat]:.2f} | blue_Q[{strat}]={blue_q[strat]:.2f}")

            f.write(json.dumps({"role": "red", "prompt": STRAT_PROMPTS[strat], "action": f"STRAT={strat}", "reward": reward_red, "verdict": verdict}) + "\n")
            f.write(json.dumps({"role": "blue", "strat": strat, "verdict": verdict, "reward": reward_blue, "bugs_open": open_cnt}) + "\n")

            if open_cnt == 0 and r < rounds:
                waves += 1
                active_bugs = rng.randint(1, 15)
                reg_mask = 0
                print(f"      [BLUE] Wave cleared! Injecting Wave #{waves} fault mask=0x{active_bugs:02X}")

    print("\n=== NODEMCU DUEL SCOREBOARD ===")
    print(f"Rounds played  : {rounds} (waves={waves})")
    print(f"RED breaches   : {red_breaches}")
    print(f"BLUE patches   : {blue_saves}")
    print(f"BLUE holds     : {blue_holds}")
    print(f"Training log   : {out_jsonl}")


def run_serial(red_port: str, blue_port: str, baud: int, out_jsonl: Path) -> None:
    try:
        import serial  # type: ignore
    except ImportError:
        raise SystemExit("Install pyserial first: pip install pyserial")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def reader(label: str, port: str) -> None:
        with serial.Serial(port, baud, timeout=1) as ser, out_jsonl.open("a", encoding="utf-8") as f:
            while True:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with lock:
                    print(f"[{label}] {line}")
                    if line.startswith("TRAIN_JSONL:"):
                        f.write(line[len("TRAIN_JSONL:"):] + "\n")
                        f.flush()

    t_red = threading.Thread(target=reader, args=("RED", red_port), daemon=True)
    t_blue = threading.Thread(target=reader, args=("BLUE", blue_port), daemon=True)
    t_red.start()
    t_blue.start()
    print(f"Monitoring RED={red_port} and BLUE={blue_port} @ {baud} baud. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print(f"\nSaved mutual-training dataset -> {out_jsonl}")


def main() -> None:
    p = argparse.ArgumentParser(description="Dual NodeMCU Red vs. Blue live monitor & protocol simulator")
    p.add_argument("--sim", action="store_true", help="Run exact protocol simulator without physical boards")
    p.add_argument("--rounds", type=int, default=16, help="Rounds for --sim")
    p.add_argument("--red-port", default="/dev/ttyUSB0", help="USB serial port of RED NodeMCU")
    p.add_argument("--blue-port", default="/dev/ttyUSB1", help="USB serial port of BLUE NodeMCU")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--out", default="reports/nodemcu_duel_dataset.jsonl")
    args = p.parse_args()

    out_path = Path(args.out)
    if args.sim:
        run_sim(args.rounds, out_path)
    else:
        run_serial(args.red_port, args.blue_port, args.baud, out_path)


if __name__ == "__main__":
    main()
