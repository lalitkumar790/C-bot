"""Coverage-guided RV32IMC mutation engine (replaces fixed test templates).

Generates and mutates real RV32IMC assembly programs (32-bit I/M + 16-bit C compressed +
subword memory + forward branches/jumps), steered by coverage gaps and the BitNet b1.58 SLM.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import List, Set, Tuple

# Safe general-purpose registers (avoid x2/sp so QEMU Linux stack stays untouched)
WORK_REGS = ["x1", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15"]
C_REGS = ["x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15"]  # RVC compressed register subset

BOUNDARY_IMMS = [0, 1, -1, 2, -2, 7, -8, 15, 16, -16, 31, 255, -256, 2047, -2048]
C_IMMS = [0, 1, -1, 3, -4, 7, -8, 15, -16, 31, -32]

R_ALU_OPS = ["add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and"]
R_M_OPS = ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"]
I_ALU_OPS = ["addi", "slti", "sltiu", "xori", "ori", "andi"]
SHIFT_IMM_OPS = ["slli", "srli", "srai"]
BRANCH_OPS = ["beq", "bne", "blt", "bge", "bltu", "bgeu"]
LOAD_OPS = ["lb", "lh", "lw", "lbu", "lhu"]
STORE_OPS = ["sb", "sh", "sw"]


@dataclass
class CorpusEntry:
    asm: List[str]
    coverage: Set[str] = field(default_factory=set)
    generation: int = 0


class RV32IMCMutator:
    """Coverage-guided mutator with 8 mutation operators steered by coverage/SLM focus."""

    def __init__(self, seed: int = 2026) -> None:
        self.rng = random.Random(seed)
        self._lbl_counter = 0
        self.corpus: List[CorpusEntry] = [
            CorpusEntry(asm=[
                "addi x10, x0, 13",
                "c.addi x10, -5",
                "mul x11, x10, x10",
            ]),
            CorpusEntry(asm=[
                "lui x5, 0x200",
                "addi x6, x0, -1",
                "sw x6, 0(x5)",
                "lw x7, 0(x5)",
                "lbu x8, 0(x5)",
            ]),
        ]

    def _next_lbl(self, prefix: str = "L") -> str:
        self._lbl_counter += 1
        return f"{prefix}_{self._lbl_counter}"

    def _rand_reg(self, allow_x0: bool = False, compressed: bool = False) -> str:
        if compressed:
            return self.rng.choice(C_REGS)
        pool = WORK_REGS + (["x0"] if allow_x0 else [])
        return self.rng.choice(pool)

    def _gen_insn(self, focus: str) -> List[str]:
        """Generate 1-4 instructions biased toward `focus` (e.g. 'compressed', 'm_ext', 'mem', 'branch', 'alu')."""
        r1, r2, rd = self._rand_reg(), self._rand_reg(), self._rand_reg(allow_x0=self.rng.random() < 0.1)

        if focus == "compressed":
            c1, c2 = self._rand_reg(compressed=True), self._rand_reg(compressed=True)
            imm = self.rng.choice(C_IMMS)
            choice = self.rng.choice([
                f"c.li {c1}, {imm}",
                f"c.addi {c1}, {imm if imm != 0 else 1}",
                f"c.mv {c1}, {c2}",
                f"c.add {c1}, {c2}",
                f"c.sub {c1}, {c2}",
                f"c.xor {c1}, {c2}",
                f"c.or {c1}, {c2}",
                f"c.and {c1}, {c2}",
                f"c.slli {c1}, {self.rng.randint(1, 31)}",
                f"c.srli {c1}, {self.rng.randint(1, 31)}",
                f"c.srai {c1}, {self.rng.randint(1, 31)}",
            ])
            return [choice]

        if focus == "m_ext":
            op = self.rng.choice(R_M_OPS)
            # Bias operands toward tricky 0, -1, INT_MIN corners
            corner = self.rng.random()
            if corner < 0.3:
                return [f"lui {r1}, 0x80000", f"addi {r2}, x0, -1", f"{op} {rd}, {r1}, {r2}"]
            if corner < 0.55:
                return [f"addi {r1}, x0, {self.rng.choice(BOUNDARY_IMMS)}", f"addi {r2}, x0, 0", f"{op} {rd}, {r1}, {r2}"]
            return [f"{op} {rd}, {r1}, {r2}"]

        if focus == "mem":
            base = self._rand_reg()
            st = self.rng.choice(STORE_OPS)
            ld = self.rng.choice(LOAD_OPS)
            if st == "sw" or ld == "lw":
                off = self.rng.choice([0, 4, 8, 12, 16, 20, 24])
            elif st == "sh" or ld in ("lh", "lhu"):
                off = self.rng.choice([0, 2, 4, 6, 8, 10])
            else:
                off = self.rng.choice([0, 1, 2, 3, 4, 5])
            return [
                f"lui {base}, 0x200",
                f"addi {r1}, x0, {self.rng.choice(BOUNDARY_IMMS)}",
                f"{st} {r1}, {off}({base})",
                f"{ld} {rd}, {off}({base})",
            ]

        if focus == "branch":
            lbl = self._next_lbl("B")
            bop = self.rng.choice(BRANCH_OPS)
            if self.rng.random() < 0.3:
                # Compressed branch
                c1 = self._rand_reg(compressed=True)
                cb = self.rng.choice(["c.beqz", "c.bnez"])
                return [
                    f"{cb} {c1}, {lbl}",
                    f"c.addi {c1}, 3",
                    f"{lbl}: c.addi {c1}, 1",
                ]
            return [
                f"{bop} {r1}, {r2}, {lbl}",
                f"addi {rd}, x0, {self.rng.choice(BOUNDARY_IMMS)}",
                f"{lbl}: addi {rd}, {rd}, 1",
            ]

        if focus == "jump":
            lbl = self._next_lbl("J")
            if self.rng.random() < 0.4:
                return [f"c.j {lbl}", f"addi {rd}, x0, 99", f"{lbl}: c.nop"]
            return [f"jal {rd}, {lbl}", f"addi {r1}, x0, 77", f"{lbl}: addi {r1}, {r1}, 1"]

        # General ALU / shifts / LUI / AUIPC
        kind = self.rng.random()
        if kind < 0.35:
            return [f"{self.rng.choice(R_ALU_OPS)} {rd}, {r1}, {r2}"]
        if kind < 0.65:
            return [f"{self.rng.choice(I_ALU_OPS)} {rd}, {r1}, {self.rng.choice(BOUNDARY_IMMS)}"]
        if kind < 0.85:
            return [f"{self.rng.choice(SHIFT_IMM_OPS)} {rd}, {r1}, {self.rng.randint(0, 31)}"]
        return [f"{self.rng.choice(['lui', 'auipc'])} {rd}, {self.rng.choice([0, 1, 0x12345, 0x80000, 0xfffff])}"]

    def _pick_focus(self, uncovered: Set[str], slm_strategy: str = "") -> str:
        """Use uncovered coverage bins + SLM hint to bias which mutation operator runs."""
        if slm_strategy in ("signed_vs_unsigned_cmp", "smoke_alu", "x0_immutability"):
            if self.rng.random() < 0.45:
                return "alu"
        elif slm_strategy == "load_use_hazard" or slm_strategy == "store_load_roundtrip":
            if self.rng.random() < 0.55:
                return "mem"
        elif slm_strategy in ("branch_flush_shadow", "jal_jalr_control"):
            if self.rng.random() < 0.55:
                return self.rng.choice(["branch", "jump"])

        # Bias toward whatever functional coverage areas still have uncovered bins
        buckets = []
        if any(b.startswith("op:mul") or b.startswith("op:div") or b.startswith("op:rem") for b in uncovered):
            buckets.append("m_ext")
        if any(b.startswith("op:lb") or b.startswith("op:lh") or b.startswith("op:sb") or b.startswith("op:sh") for b in uncovered):
            buckets.append("mem")
        if any(b.startswith("op:b") for b in uncovered):
            buckets.append("branch")
        if any(b in uncovered for b in ("isa:compressed_16bit", "isa:unaligned_2byte_pc")):
            buckets.append("compressed")
        if any(b in uncovered for b in ("op:jal", "op:jalr", "op:auipc")):
            buckets.append("jump")
        buckets.append("alu")
        return self.rng.choice(buckets)

    def mutate(self, uncovered: Set[str], slm_strategy: str = "") -> Tuple[str, List[str]]:
        """Pick a corpus seed and apply 1-2 mutations; returns (mutation_name, asm_lines)."""
        base = list(self.rng.choice(self.corpus).asm)
        focus = self._pick_focus(uncovered, slm_strategy)
        op_name = f"MUT_{focus.upper()}"

        # Apply 1-2 structural mutations while keeping labels valid
        for _ in range(self.rng.randint(1, 2)):
            roll = self.rng.random()
            if roll < 0.45 or len(base) < 3:
                # Insert new focused instructions at a safe position
                pos = self.rng.randint(0, len(base))
                new_insns = self._gen_insn(focus)
                base[pos:pos] = new_insns
                op_name = f"INSERT_{focus.upper()}"
            elif roll < 0.68:
                # Mutate hazard distance (insert/remove c.nop or nop)
                pos = self.rng.randint(0, len(base))
                if self.rng.random() < 0.5:
                    base.insert(pos, self.rng.choice(["nop", "c.nop"]))
                    op_name = "HAZARD_PAD"
                else:
                    nops = [i for i, l in enumerate(base) if l.strip() in ("nop", "c.nop")]
                    if nops:
                        base.pop(self.rng.choice(nops))
                        op_name = "HAZARD_COMPRESS"
            elif roll < 0.85 and len(self.corpus) >= 2:
                # Splice tail from another corpus seed (label-free suffix)
                other = [l for l in self.rng.choice(self.corpus).asm if ":" not in l and not any(b in l for b in BRANCH_OPS + ["jal", "c.j", "c.beqz", "c.bnez"])]
                if other:
                    base.extend(other[:3])
                    op_name = "SPLICE_CORPUS"
            else:
                # Drop a random non-label, non-branch line to keep programs tight
                droppable = [i for i, l in enumerate(base) if ":" not in l and not any(b in l for b in BRANCH_OPS + ["jal", "c.j", "c.beqz", "c.bnez"])]
                if droppable:
                    base.pop(self.rng.choice(droppable))
                    op_name = "TRIM_MUT"

        # Keep test size bounded so simulations stay fast
        if len(base) > 18:
            # Trim only label-free / non-branch lines from the front
            out = []
            for ln in base:
                if len(out) >= 16 and ":" not in ln and not any(b in ln for b in BRANCH_OPS + ["jal", "c.j", "c.beqz", "c.bnez"]):
                    continue
                out.append(ln)
            base = out

        return op_name, base

    def record_if_interesting(self, asm: List[str], new_cov: Set[str], generation: int) -> bool:
        if new_cov:
            self.corpus.append(CorpusEntry(asm=list(asm), coverage=set(new_cov), generation=generation))
            if len(self.corpus) > 128:
                # Keep initial seeds + most recent high-value entries
                self.corpus = self.corpus[:2] + self.corpus[-120:]
            return True
        return False
