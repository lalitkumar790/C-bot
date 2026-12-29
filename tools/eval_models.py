"""Evaluate all trained .tlm models across train, val_gen, and hard val_oov splits."""
from __future__ import annotations
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "slm_engine" / "build" / "nano_ternary_cli"
MODELS = ROOT / "slm_engine" / "models"
DATA = ROOT / "slm_engine" / "data"


def eval_one(model_path: Path, split_path: Path) -> dict:
    proc = subprocess.run(
        [str(CLI), str(model_path), "--eval", str(split_path)],
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout + proc.stderr
    m_acc = re.search(r":\s*(\d+)/(\d+)\s*\(\s*([\d.]+)%", out)
    m_lat = re.search(r"([\d.]+)\s+ms/cmd\s+\|\s+(\d+)\s+tok/s", out)
    m_sram = re.search(r"runtime SRAM=([\d.]+)\s+KB", out)
    return {
        "ok": int(m_acc.group(1)),
        "total": int(m_acc.group(2)),
        "pct": float(m_acc.group(3)),
        "ms": float(m_lat.group(1)),
        "tok_s": int(m_lat.group(2)),
        "sram_kb": float(m_sram.group(1)),
    }


def main() -> None:
    models = sorted(p for p in MODELS.glob("*.tlm") if p.name != "hound_planner_base3.tlm")
    print(f"{'Model':<22} {'KB':>6} {'SRAM':>5} {'Train':>14} {'Val-GEN':>14} {'Val-OOV':>14} {'ms/cmd':>7} {'tok/s':>7}")
    print("-" * 96)

    rows = []
    for m in models:
        kb = m.stat().st_size / 1024.0
        tr = eval_one(m, DATA / "train.txt")
        gn = eval_one(m, DATA / "val_gen.txt")
        ov = eval_one(m, DATA / "val_oov.txt")
        score = round(0.45 * gn["pct"] + 0.45 * ov["pct"] + 0.10 * tr["pct"], 2)
        row = {
            "name": m.stem,
            "file": m.name,
            "size_kb": round(kb, 2),
            "sram_kb": gn["sram_kb"],
            "ms_per_cmd": gn["ms"],
            "tok_s": gn["tok_s"],
            "train": tr,
            "val_gen": gn,
            "val_oov": ov,
            "composite_score": score,
        }
        rows.append(row)
        print(
            f"{m.stem:<22} {kb:>6.1f} {gn['sram_kb']:>5.1f} "
            f"{tr['ok']:>4}/{tr['total']:<4} ({tr['pct']:>4.1f}%) "
            f"{gn['ok']:>3}/{gn['total']:<3} ({gn['pct']:>5.1f}%) "
            f"{ov['ok']:>3}/{ov['total']:<3} ({ov['pct']:>5.1f}%) "
            f"{gn['ms']:>7.3f} {gn['tok_s']:>7}"
        )

    b3 = [r for r in rows if r["name"].startswith("b3_")]
    winner = max(b3, key=lambda r: (r["composite_score"], -r["size_kb"]))
    shutil.copy2(MODELS / winner["file"], MODELS / "hound_planner_base3.tlm")

    print("\n=== WINNER (BitNet b1.58 base-3 ternary) ===")
    print(f"{winner['name']} -> slm_engine/models/hound_planner_base3.tlm")
    print(f"Size={winner['size_kb']} KB | SRAM={winner['sram_kb']} KB | Composite={winner['composite_score']}")

    out_json = ROOT / "reports" / "slm_sweep.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": rows, "winner": winner["name"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
