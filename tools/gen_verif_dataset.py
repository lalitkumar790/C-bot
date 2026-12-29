"""Generate a MUCH harder, realistic RV32I verification-planner dataset for BitNet b1.58.

Unlike the v1 single-tag toy set, v2 trains the ternary SLM to emit a 4-field structured plan:
    STRAT=<tactic> TARGET=<block> MODE=<DIRECTED|BOUNDARY|STRESS|FUZZ> RISK=<HIGH|MED|LOW>

And builds THREE strict splits so we measure real generalization (not memorization):
    - data/train.txt    : training prompts
    - data/val_gen.txt  : unseen synonym/template/modifier combinations
    - data/val_oov.txt  : hard noisy OOV prompts (unknown filler words, reordered cues, terse alerts)
"""
from __future__ import annotations
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "slm_engine" / "data"

SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"] + [str(i) for i in range(10)]

# (target_tuple, train_cores, gen_cores, oov_cores)
CLASSES = [
    (
        "STRAT=SMOKE_ALU TARGET=ALU_PIPE MODE=DIRECTED RISK=LOW",
        [
            "basic add sub arithmetic smoke",
            "initial alu math sanity check",
            "missing op add check dataflow",
            "start campaign smoke alu",
            "verify add sub xor register math",
            "first pass basic integer ops",
            "no alu coverage yet run smoke",
            "check simple register arithmetic",
        ],
        [
            "run starter add sub check",
            "verify integer alu baseline",
            "missing simple arithmetic coverage",
            "kick off basic math test",
        ],
        [
            "cold boot zero cov math",
            "baseline regs add missing urgently",
            "fresh core sanity alu pls",
            "weird empty cov start arithmetic",
        ],
    ),
    (
        "STRAT=SLTU_CMP TARGET=UNSIGNED_CMP MODE=BOUNDARY RISK=HIGH",
        [
            "missing sltu sign edge case",
            "negative unsigned compare mismatch",
            "check sltu sltiu boundary",
            "signed vs unsigned comparison diff",
            "probe 0xffffffff against small int",
            "sltu returns wrong value for negative",
            "test unsigned less than immediate",
            "compare negative rs1 with positive rs2 unsigned",
        ],
        [
            "sltu bug risk negative operand",
            "unsigned compare corner case missing",
            "sltiu sign extension edge probe",
            "verify sltu handles negative bit pattern",
        ],
        [
            "cmp mismatch ff ff vs 5",
            "unsigned lt signed leak alert",
            "sltu looks signed fix probe",
            "urgent negative compare discrepancy",
        ],
    ),
    (
        "STRAT=LOAD_USE TARGET=BYPASS_MUX MODE=STRESS RISK=HIGH",
        [
            "missing load use hazard",
            "lw followed immediately by consumer",
            "stale register read after load",
            "distance one load hazard test",
            "check lw forwarding bypass mux",
            "back to back load then alu",
            "pipeline stall missing after lw",
            "read loaded value next cycle",
        ],
        [
            "stress load to use bypass",
            "immediate consumer after lw missing",
            "test forwarding stall after memory load",
            "probe stale reg on lw hazard",
        ],
        [
            "lw wb race stale val",
            "hazard dist 1 consumer broken",
            "forwarding path missed after dmem",
            "urgent load stall corner",
        ],
    ),
    (
        "STRAT=BRANCH_FLUSH TARGET=IFEX_PIPE MODE=STRESS RISK=HIGH",
        [
            "missing branch taken flush",
            "wrong path instruction after beq",
            "shadow execution leak on branch",
            "check pipeline flush when branch taken",
            "taken bne fails to squash next",
            "probe branch redirect squash logic",
            "next sequential insn commits after beq",
            "verify control hazard flush on taken",
        ],
        [
            "stress taken branch squash",
            "wrong path commit risk on bne",
            "check shadow insn after taken branch",
            "probe ifex valid flush on redirect",
        ],
        [
            "pc mismatch after taken jmp",
            "speculative shadow leak beq",
            "flush dropped next pc committed",
            "urgent control squash bug",
        ],
    ),
    (
        "STRAT=SHIFTS TARGET=SHIFTER MODE=BOUNDARY RISK=MED",
        [
            "missing srai arithmetic shift",
            "negative right shift sign bit lost",
            "check srai vs srli difference",
            "probe shift left right masking",
            "test ternary signed shift bug",
            "arithmetic shift fills zero instead one",
            "bitwise shift and logic edge",
            "verify sign extend on srai negative",
        ],
        [
            "srai sign fill corner missing",
            "compare logical and arithmetic right shift",
            "probe sra negative operand masking",
            "check shift amount 5 bit wrap",
        ],
        [
            "srai returned 3fffffff not fffffffc",
            "verilog ternary unsigned shift coercion",
            "right shift lost msb sign",
            "shifter arithmetic defect check",
        ],
    ),
    (
        "STRAT=STORE_LOAD TARGET=DMEM_PORT MODE=DIRECTED RISK=MED",
        [
            "missing sw lw roundtrip",
            "test memory store and load offset",
            "probe dmem write read persistence",
            "check word aligned store load",
            "verify multiple offsets in dmem",
            "store then nop then load value",
            "memory bus writeback sanity",
            "roundtrip data through data memory",
        ],
        [
            "check sw lw across offsets",
            "verify dmem read after write",
            "memory offset roundtrip coverage gap",
            "safe load store sequence test",
        ],
        [
            "dmem corrupt byte strobe check",
            "memory persistence addr 16 test",
            "store word lost on readback",
            "ram offset sanity pls",
        ],
    ),
    (
        "STRAT=X0_CHECK TARGET=REGFILE MODE=BOUNDARY RISK=HIGH",
        [
            "check x0 immutability zero",
            "write to zero register must discard",
            "probe x0 hardwired zero invariant",
            "addi and lui targeting x0",
            "verify x0 always reads zero",
            "prevent regfile corruption on rd zero",
            "test x0 cannot hold nonzero value",
            "hardwired zero write suppression",
        ],
        [
            "regfile x0 write guard missing",
            "verify lui x0 leaves zero",
            "check zero register stays immutable",
            "probe rd equal zero write enable",
        ],
        [
            "rd 0 nonzero leak alert",
            "x0 mutated after lui check",
            "zero reg invariant violated test",
            "regfile guard x0 urgent",
        ],
    ),
    (
        "STRAT=JAL_CTRL TARGET=PC_REDIRECT MODE=BOUNDARY RISK=MED",
        [
            "missing jal link jump",
            "check jal return address pc plus 4",
            "probe jalr clear lsb bit zero",
            "unconditional jump flush shadow",
            "verify jal target redirect logic",
            "test jalr odd address alignment",
            "link register write on jump",
            "control transfer jal and jalr",
        ],
        [
            "verify jalr masks bit zero",
            "check jump link register value",
            "probe unconditional jump redirect flush",
            "test jal offset calculation",
        ],
        [
            "jalr lsb misaligned target check",
            "ra wrong link after jump",
            "jump shadow commit pc jump",
            "uncond redirect defect probe",
        ],
    ),
    (
        "STRAT=RAND_MIX TARGET=FULL_CORE MODE=FUZZ RISK=LOW",
        [
            "all core points covered fuzz",
            "run constrained random instruction mix",
            "explore random alu and memory ops",
            "coverage full launch fuzz campaign",
            "fuzz random sequence for regressions",
            "mix random ops stress core",
            "continue exploring with random programs",
            "directed complete switch to fuzzing",
        ],
        [
            "switch to random mix fuzzing",
            "full cov continue random stress",
            "blast random instruction combos",
            "launch constrained fuzz step",
        ],
        [
            "plateau zero new cov fuzz",
            "keep hunting random chaos",
            "no gaps left try fuzz",
            "overnight soak random mix",
        ],
    ),
]

TRAIN_PREFIXES = ["", "please ", "next ", "agent ", "plan ", "run ", "priority ", "alert "]
TRAIN_SUFFIXES = ["", " now", " please", " on rv32i", " core", " rtl", " fast"]

GEN_PREFIXES = ["scheduler ", "bot ", "urgent ", "cycle "]
GEN_SUFFIXES = [" today", " target", " check", " picorv32"]

# Deliberately unseen OOV noise words to stress-test robustness
OOV_NOISE = ["telemetry", "watchdog", "silicon", "waveform", "regression", "verif", "anomaly"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261229)

    train_s = []
    gen_s = []
    oov_s = []

    for target, tr_cores, gn_cores, ov_cores in CLASSES:
        for c in tr_cores:
            for pre in TRAIN_PREFIXES:
                for suf in TRAIN_SUFFIXES:
                    p = (pre + c + suf).strip()
                    train_s.append((p, target))
        # Ensure we include a small sample of gen prefixes/suffixes only on non-overlapping combos
        for c in gn_cores:
            for pre in GEN_PREFIXES:
                for suf in GEN_SUFFIXES:
                    gen_s.append(((pre + c + suf).strip(), target))
        for c in ov_cores:
            for _ in range(8):
                toks = c.split()
                if rng.random() < 0.7:
                    toks.insert(rng.randint(0, len(toks)), rng.choice(OOV_NOISE))
                if rng.random() < 0.4 and len(toks) > 2:
                    i, j = rng.sample(range(len(toks)), 2)
                    toks[i], toks[j] = toks[j], toks[i]
                oov_s.append((" ".join(toks), target))

    rng.shuffle(train_s)
    rng.shuffle(gen_s)
    rng.shuffle(oov_s)

    # Deduplicate prompt strings within each split
    train_s = list(dict.fromkeys(train_s))
    gen_s = list(dict.fromkeys(gen_s))
    oov_s = list(dict.fromkeys(oov_s))

    # Build vocab ONLY from train set (so GEN/OOV truly test unknown words -> <UNK>!)
    vocab_words = set()
    for p, t in train_s:
        for tok in p.split() + t.split():
            vocab_words.add(tok)
    vocab = SPECIAL + sorted(w for w in vocab_words if w not in SPECIAL)

    (DATA_DIR / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (DATA_DIR / "train.txt").write_text("\n".join(f"{p}\t{t}" for p, t in train_s) + "\n", encoding="utf-8")
    (DATA_DIR / "val_gen.txt").write_text("\n".join(f"{p}\t{t}" for p, t in gen_s) + "\n", encoding="utf-8")
    (DATA_DIR / "val_oov.txt").write_text("\n".join(f"{p}\t{t}" for p, t in oov_s) + "\n", encoding="utf-8")
    # Also keep val.txt pointing to val_gen for Makefile compat
    (DATA_DIR / "val.txt").write_text("\n".join(f"{p}\t{t}" for p, t in gen_s) + "\n", encoding="utf-8")

    # Report OOV rate honestly
    vset = set(vocab)
    def unk_rate(rows):
        tot = sum(len(p.split()) for p, _ in rows)
        unk = sum(1 for p, _ in rows for w in p.split() if w not in vset)
        return 100.0 * unk / max(tot, 1)

    print(f"Vocab size   : {len(vocab)}")
    print(f"Train rows   : {len(train_s)}")
    print(f"Val-GEN rows : {len(gen_s)} (unseen token rate: {unk_rate(gen_s):.1f}%)")
    print(f"Val-OOV rows : {len(oov_s)} (unseen token rate: {unk_rate(oov_s):.1f}%)")


if __name__ == "__main__":
    main()
