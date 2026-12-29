"""Generate a compact RV32I verification-planner dataset for BitNet b1.58 (SLMinferenceEngine).

Format matches `slm_engine/src/train_bitnet.c`:
    <prompt tokens>\t<target action tokens>
"""
from __future__ import annotations
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "slm_engine" / "data"

SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"] + [str(i) for i in range(10)]

STRATEGIES = {
    "STRAT=SMOKE_ALU": [
        "need add sub alu smoke",
        "missing op add check basic math",
        "start campaign smoke alu test",
        "uncovered add sub xor dataflow",
        "check basic arithmetic first",
        "run initial alu smoke",
    ],
    "STRAT=SLTU_CMP": [
        "missing sltu sign edge case",
        "need unsigned comparison sltu sltiu",
        "probe negative sltu boundary",
        "uncovered edge sltu sign diff",
        "check signed vs unsigned compare",
        "test sltu negative operand",
    ],
    "STRAT=LOAD_USE": [
        "missing load use hazard",
        "need lw consumer stall test",
        "probe distance one load hazard",
        "uncovered hazard load use",
        "check lw forwarding bypass",
        "test stale register after lw",
    ],
    "STRAT=BRANCH_FLUSH": [
        "missing branch taken flush",
        "need beq wrong path shadow test",
        "probe branch flush pipeline",
        "uncovered branch beq taken",
        "check shadow instruction after branch",
        "test taken branch redirect",
    ],
    "STRAT=SHIFTS": [
        "missing srai arithmetic shift",
        "need srai srli slli logic test",
        "probe negative shift right",
        "uncovered op srai signed shift",
        "check arithmetic vs logical shift",
        "test shift and bitwise ops",
    ],
    "STRAT=STORE_LOAD": [
        "missing sw lw roundtrip",
        "need memory store load test",
        "probe dmem offset read write",
        "uncovered op sw memory",
        "check safe store load nop",
        "test memory offset roundtrip",
    ],
    "STRAT=X0_CHECK": [
        "check x0 immutability zero",
        "need write zero register test",
        "probe x0 hardwired zero",
        "uncovered x0 write discard",
        "test addi lui into x0",
        "verify x0 always reads zero",
    ],
    "STRAT=JAL_CTRL": [
        "missing jal link jump",
        "need jal control flush test",
        "probe jump target redirect",
        "uncovered op jal",
        "check jal link register flush",
        "test unconditional jump shadow",
    ],
    "STRAT=RAND_MIX": [
        "all core points covered fuzz",
        "run random constrained mix",
        "explore random alu and memory",
        "coverage full launch random fuzz",
        "fuzz random instruction sequence",
        "mix random ops for regression",
    ],
}

PREFIXES = ["", "please ", "next ", "agent ", "plan "]
SUFFIXES = ["", " now", " please", " on rv32i", " core"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    samples = []
    for target, templates in STRATEGIES.items():
        for tpl in templates:
            for pre in PREFIXES:
                for suf in SUFFIXES:
                    p = (pre + tpl + suf).strip()
                    samples.append((p, target))

    rng.shuffle(samples)
    split = int(len(samples) * 0.85)
    train_s = samples[:split]
    val_s = samples[split:]

    # Build vocab strictly from special tokens + all words appearing in prompts/targets
    words = set()
    for p, t in samples:
        for tok in p.split() + t.split():
            words.add(tok)
    vocab = SPECIAL + sorted(w for w in words if w not in SPECIAL)

    (DATA_DIR / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (DATA_DIR / "train.txt").write_text("\n".join(f"{p}\t{t}" for p, t in train_s) + "\n", encoding="utf-8")
    (DATA_DIR / "val.txt").write_text("\n".join(f"{p}\t{t}" for p, t in val_s) + "\n", encoding="utf-8")

    print(f"Vocab size : {len(vocab)}")
    print(f"Train rows : {len(train_s)}")
    print(f"Val rows   : {len(val_s)}")


if __name__ == "__main__":
    main()
