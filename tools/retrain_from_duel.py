"""Retrain the BitNet b1.58 planner (`hound_planner_base3.tlm`) from real ESP32/NodeMCU duel logs!

Reads `reports/nodemcu_duel_dataset.jsonl` (e.g. your 15,168-row 3-hour hardware run),
selects real high-reward RED breaches (mapped to their full 4-field target plans),
combines them with `slm_engine/data/train.txt`, trains a fresh base-3 ternary BitNet b1.58
model in pure C11, evaluates on `val_gen` + `val_oov`, and regenerates:
    - slm_engine/models/hound_planner_base3.tlm
    - firmware/nodemcu_duel/include/model_data.h  (ready to flash to ESP32!)

Usage:
    python3 tools/retrain_from_duel.py --duel-log reports/nodemcu_duel_dataset.jsonl
    python3 tools/retrain_from_duel.py --dry-run   # preview dataset mix without overwriting model
"""
from __future__ import annotations
import argparse
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG = ROOT / "slm_engine"
DATA = ENG / "data"
MODELS = ENG / "models"

FULL_TARGET = {
    "STRAT=SMOKE_ALU": "STRAT=SMOKE_ALU TARGET=ALU_PIPE MODE=DIRECTED RISK=LOW",
    "STRAT=SLTU_CMP": "STRAT=SLTU_CMP TARGET=UNSIGNED_CMP MODE=BOUNDARY RISK=HIGH",
    "STRAT=LOAD_USE": "STRAT=LOAD_USE TARGET=BYPASS_MUX MODE=STRESS RISK=HIGH",
    "STRAT=BRANCH_FLUSH": "STRAT=BRANCH_FLUSH TARGET=IFEX_PIPE MODE=STRESS RISK=HIGH",
    "STRAT=SHIFTS": "STRAT=SHIFTS TARGET=SHIFTER MODE=BOUNDARY RISK=MED",
    "STRAT=STORE_LOAD": "STRAT=STORE_LOAD TARGET=DMEM_PORT MODE=DIRECTED RISK=MED",
    "STRAT=X0_CHECK": "STRAT=X0_CHECK TARGET=REGFILE MODE=BOUNDARY RISK=HIGH",
    "STRAT=JAL_CTRL": "STRAT=JAL_CTRL TARGET=PC_REDIRECT MODE=BOUNDARY RISK=MED",
    "STRAT=RAND_MIX": "STRAT=RAND_MIX TARGET=FULL_CORE MODE=FUZZ RISK=LOW",
}


def eval_split(cli_bin: Path, model_path: Path, split_path: Path) -> str:
    proc = subprocess.run([str(cli_bin), str(model_path), "--eval", str(split_path)],
                          capture_output=True, text=True, check=True)
    out = proc.stdout + proc.stderr
    m_acc = re.search(r":\s*(\d+)/(\d+)\s*\(\s*([\d.]+)%", out)
    m_lat = re.search(r"([\d.]+)\s+ms/cmd\s+\|\s+(\d+)\s+tok/s", out)
    if not m_acc:
        return out.strip()
    lat = f" | {m_lat.group(1)} ms/cmd | {m_lat.group(2)} tok/s" if m_lat else ""
    return f"{m_acc.group(1)}/{m_acc.group(2)} ({m_acc.group(3)}%){lat}"


def main() -> None:
    p = argparse.ArgumentParser(description="Retrain BitNet b1.58 from real ESP32/NodeMCU duel JSONL")
    p.add_argument("--duel-log", default="reports/nodemcu_duel_dataset.jsonl")
    p.add_argument("--max-replay", type=int, default=1200, help="Cap real-hardware breach rows blended into train")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--dry-run", action="store_true", help="Build merged dataset stats only; skip training/overwrite")
    args = p.parse_args()

    duel_path = Path(args.duel_log)
    if not duel_path.exists():
        raise SystemExit(f"Duel log not found: {duel_path}")

    # Load existing base training rows (4-field structured plans)
    base_rows = [l for l in (DATA / "train.txt").read_text(encoding="utf-8").splitlines() if "\t" in l]

    # Extract high-reward real hardware RED examples
    hw_breaches = []
    hw_stats = Counter()
    with duel_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("role") != "red":
                continue
            action = str(rec.get("action", "")).strip()
            prompt = str(rec.get("prompt", "")).strip()
            verdict = str(rec.get("verdict", ""))
            reward = float(rec.get("reward", 0.0))
            if action in FULL_TARGET and prompt and (verdict.startswith("BREACH") or reward >= 5.0):
                hw_breaches.append(f"{prompt}\t{FULL_TARGET[action]}")
                hw_stats[action] += 1

    rng = random.Random(2026)
    rng.shuffle(hw_breaches)
    selected_hw = hw_breaches[: args.max_replay]

    merged = list(base_rows) + selected_hw
    rng.shuffle(merged)
    merged_path = DATA / "train_merged.txt"
    merged_path.write_text("\n".join(merged) + "\n", encoding="utf-8")

    print(f"Base train rows          : {len(base_rows)}")
    print(f"Real hardware breaches   : {len(hw_breaches)} (blending {len(selected_hw)})")
    print(f"Hardware breach breakdown: {dict(hw_stats)}")
    print(f"Merged train file        : {merged_path} ({len(merged)} rows)")

    if args.dry_run:
        print("\n[dry-run] Skipping training and model_data.h export.")
        return

    train_bin = ENG / "build" / "nano_ternary_train"
    cli_bin = ENG / "build" / "nano_ternary_cli"
    if not train_bin.exists() or not cli_bin.exists():
        print("\nBuilding nano_ternary_train and nano_ternary_cli...")
        subprocess.run(["make", "-C", str(ENG)], check=True)

    out_model = MODELS / "hound_planner_base3.tlm"
    cmd = [
        str(train_bin),
        "--vocab", str(DATA / "vocab.txt"),
        "--train", str(merged_path),
        "--val", str(DATA / "val_gen.txt"),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--dim", "96",
        "--hidden", "256",
        "--layers", "2",
        "--heads", "4",
        "--kv-heads", "1",
        "--seq", "36",
        "--batch", "16",
        "--fmt", "base3",
        "--out", str(out_model),
    ]
    print(f"\nTraining BitNet b1.58 base-3 model -> {out_model} ...")
    subprocess.run(cmd, check=True)

    print("\n=== POST-RETRAIN EVALUATION ===")
    print(f"  Val-GEN : {eval_split(cli_bin, out_model, DATA / 'val_gen.txt')}")
    print(f"  Val-OOV : {eval_split(cli_bin, out_model, DATA / 'val_oov.txt')}")

    header_out = ROOT / "firmware" / "nodemcu_duel" / "include" / "model_data.h"
    subprocess.run([sys.executable, str(ROOT / "tools" / "embed_tlm_header.py"), str(out_model), str(header_out)], check=True)
    print("\nDone! Reflash your ESP32 with:")
    print("  cd firmware/nodemcu_duel && pio run -e esp32_red -t upload --upload-port COM6")


if __name__ == "__main__":
    main()
