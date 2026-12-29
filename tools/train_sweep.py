"""Systematic hyperparameter & architecture sweep for BitNet b1.58 (SLMinferenceEngine).

Trains multiple pure-C11 models on v2 multi-field data, evaluates EXACT MATCH on:
  - train.txt   (4032 rows)
  - val_gen.txt (576 rows, 32.2% unseen tokens)
  - val_oov.txt (257 rows, 49.0% unseen tokens + noise/reordering)

Prints a clean leaderboard and saves the winning ternary-base3 model to:
  slm_engine/models/hound_planner_base3.tlm
"""
from __future__ import annotations
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG = ROOT / "slm_engine"
TRAIN_BIN = ENG / "build" / "nano_ternary_train"
CLI_BIN = ENG / "build" / "nano_ternary_cli"
MODELS = ENG / "models"
DATA = ENG / "data"

CANDIDATES = [
    {"name": "fp32_d64_l2",  "fmt": "fp32",  "dim": 64,  "hidden": 128, "layers": 2, "heads": 4, "kv": 1, "epochs": 20, "lr": 0.005, "batch": 16},
    {"name": "b3_d64_l2_e20","fmt": "base3", "dim": 64,  "hidden": 128, "layers": 2, "heads": 4, "kv": 1, "epochs": 20, "lr": 0.006, "batch": 16},
    {"name": "b3_d64_l2_e30","fmt": "base3", "dim": 64,  "hidden": 192, "layers": 2, "heads": 4, "kv": 1, "epochs": 30, "lr": 0.005, "batch": 16},
    {"name": "b3_d96_l2_e25","fmt": "base3", "dim": 96,  "hidden": 256, "layers": 2, "heads": 4, "kv": 1, "epochs": 25, "lr": 0.004, "batch": 16},
    {"name": "b3_d64_l3_e25","fmt": "base3", "dim": 64,  "hidden": 192, "layers": 3, "heads": 4, "kv": 1, "epochs": 25, "lr": 0.004, "batch": 16},
    {"name": "b3_d96_l3_e25","fmt": "base3", "dim": 96,  "hidden": 256, "layers": 3, "heads": 4, "kv": 2, "epochs": 25, "lr": 0.003, "batch": 16},
]


def eval_split(model_path: Path, split_path: Path) -> dict:
    proc = subprocess.run(
        [str(CLI_BIN), str(model_path), "--eval", str(split_path)],
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout + proc.stderr
    m_acc = re.search(r":\s+(\d+)/(\d+)\s+\(([\d.]+)%", out)
    m_lat = re.search(r"([\d.]+)\s+ms/cmd\s+\|\s+(\d+)\s+tok/s", out)
    m_sram = re.search(r"runtime SRAM=([\d.]+)\s+KB", out)
    return {
        "ok": int(m_acc.group(1)) if m_acc else 0,
        "total": int(m_acc.group(2)) if m_acc else 0,
        "pct": float(m_acc.group(3)) if m_acc else 0.0,
        "ms": float(m_lat.group(1)) if m_lat else 0.0,
        "tok_s": int(m_lat.group(2)) if m_lat else 0,
        "sram_kb": float(m_sram.group(1)) if m_sram else 0.0,
    }


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"{'Model':<16} {'Fmt':<6} {'KB':>7} {'SRAM':>6} {'Train%':>7} {'GEN%':>7} {'OOV%':>7} {'ms/cmd':>7} {'tok/s':>7}")
    print("-" * 82)

    for cfg in CANDIDATES:
        out_path = MODELS / f"{cfg['name']}.tlm"
        cmd = [
            str(TRAIN_BIN),
            "--vocab", str(DATA / "vocab.txt"),
            "--train", str(DATA / "train.txt"),
            "--val", str(DATA / "val_gen.txt"),
            "--epochs", str(cfg["epochs"]),
            "--lr", str(cfg["lr"]),
            "--dim", str(cfg["dim"]),
            "--hidden", str(cfg["hidden"]),
            "--layers", str(cfg["layers"]),
            "--heads", str(cfg["heads"]),
            "--kv-heads", str(cfg["kv"]),
            "--seq", "36",
            "--batch", str(cfg["batch"]),
            "--out", str(out_path),
        ]
        if cfg["fmt"] == "fp32":
            cmd.append("--fp32")
        else:
            cmd.extend(["--fmt", "base3"])

        t0 = time.time()
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        train_s = time.time() - t0

        size_kb = out_path.stat().st_size / 1024.0
        tr = eval_split(out_path, DATA / "train.txt")
        gn = eval_split(out_path, DATA / "val_gen.txt")
        ov = eval_split(out_path, DATA / "val_oov.txt")

        row = {
            **cfg,
            "size_kb": round(size_kb, 2),
            "sram_kb": gn["sram_kb"],
            "train_s": round(train_s, 1),
            "train": tr,
            "val_gen": gn,
            "val_oov": ov,
            # Composite score favors unseen GEN + hard OOV generalization
            "score": round(0.45 * gn["pct"] + 0.45 * ov["pct"] + 0.10 * tr["pct"], 2),
        }
        results.append(row)
        print(
            f"{cfg['name']:<16} {cfg['fmt']:<6} {size_kb:>7.1f} {gn['sram_kb']:>6.1f} "
            f"{tr['pct']:>6.1f}% {gn['pct']:>6.1f}% {ov['pct']:>6.1f}% {gn['ms']:>7.3f} {gn['tok_s']:>7}",
            flush=True,
        )

    # Pick best ternary-base3 model by composite GEN+OOV score (tie-break: smaller size)
    b3_only = [r for r in results if r["fmt"] == "base3"]
    winner = max(b3_only, key=lambda r: (r["score"], -r["size_kb"]))
    win_src = MODELS / f"{winner['name']}.tlm"
    win_dst = MODELS / "hound_planner_base3.tlm"
    shutil.copy2(win_src, win_dst)

    print("\n=== WINNER (BitNet b1.58 base3) ===")
    print(f"Model : {winner['name']} -> {win_dst}")
    print(f"Size  : {winner['size_kb']} KB | Runtime SRAM: {winner['sram_kb']} KB")
    print(f"Scores: Train={winner['train']['pct']:.1f}% | GEN={winner['val_gen']['pct']:.1f}% | OOV={winner['val_oov']['pct']:.1f}% | Composite={winner['score']}")

    out_json = ROOT / "reports" / "slm_sweep.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": results, "winner": winner["name"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
