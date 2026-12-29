"""Golden RV32I reference simulator with step-by-step commit trace and functional coverage."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Set

MASK32 = 0xFFFFFFFF


def _s32(x: int) -> int:
    x &= MASK32
    return x - 0x100000000 if x & 0x80000000 else x


def _sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val & (sign - 1)) - (val & sign)


@dataclass
class CommitEvent:
    pc: int
    insn: int
    rd_we: bool
    rd: int
    val: int

    def to_dict(self) -> Dict:
        return {
            "pc": self.pc,
            "insn": f"0x{self.insn:08x}",
            "rd_we": int(self.rd_we),
            "rd": self.rd,
            "val": f"0x{self.val & MASK32:08x}",
        }


@dataclass
class RunResult:
    commits: List[CommitEvent] = field(default_factory=list)
    halted: bool = False
    cycles: int = 0
    coverage: Set[str] = field(default_factory=set)
    error: str = ""


def run_golden(words: List[int], max_steps: int = 200) -> RunResult:
    imem = list(words) + [0x00100073] * max(0, 256 - len(words))
    dmem = [0] * 256
    regs = [0] * 32
    pc = 0
    prev_load_rd = -1

    res = RunResult()

    for step in range(max_steps):
        idx = (pc >> 2) & 0xFF
        insn = imem[idx] & MASK32

        opcode = insn & 0x7F
        rd = (insn >> 7) & 0x1F
        funct3 = (insn >> 12) & 0x7
        rs1 = (insn >> 15) & 0x1F
        rs2 = (insn >> 20) & 0x1F
        funct7 = (insn >> 25) & 0x7F

        imm_i = _sext((insn >> 20) & 0xFFF, 12)
        imm_s = _sext(((insn >> 25) << 5) | ((insn >> 7) & 0x1F), 12)
        imm_b = _sext(
            (((insn >> 31) & 1) << 12)
            | (((insn >> 7) & 1) << 11)
            | (((insn >> 25) & 0x3F) << 5)
            | (((insn >> 8) & 0xF) << 1),
            13,
        )
        imm_u = insn & 0xFFFFF000
        imm_j = _sext(
            (((insn >> 31) & 1) << 20)
            | (((insn >> 12) & 0xFF) << 12)
            | (((insn >> 20) & 1) << 11)
            | (((insn >> 21) & 0x3FF) << 1),
            21,
        )

        rs1_val = regs[rs1] & MASK32
        rs2_val = regs[rs2] & MASK32

        # Functional coverage: track load-use hazards (distance=1)
        uses_rs1 = opcode in (0b0010011, 0b0110011, 0b0000011, 0b0100011, 0b1100011, 0b1100111)
        uses_rs2 = opcode in (0b0110011, 0b0100011, 0b1100011)
        if prev_load_rd > 0 and ((uses_rs1 and rs1 == prev_load_rd) or (uses_rs2 and rs2 == prev_load_rd)):
            res.coverage.add("hazard:load_use")

        rd_we = False
        rd_val = 0
        next_pc = (pc + 4) & MASK32
        cur_load_rd = -1

        if opcode == 0b0110111:  # LUI
            rd_we, rd_val = True, imm_u & MASK32
            res.coverage.add("op:lui")
        elif opcode == 0b0010111:  # AUIPC
            rd_we, rd_val = True, (pc + imm_u) & MASK32
            res.coverage.add("op:auipc")
        elif opcode == 0b1101111:  # JAL
            rd_we, rd_val = True, (pc + 4) & MASK32
            next_pc = (pc + imm_j) & MASK32
            res.coverage.add("op:jal")
        elif opcode == 0b1100111:  # JALR
            rd_we, rd_val = True, (pc + 4) & MASK32
            next_pc = (rs1_val + imm_i) & 0xFFFFFFFE
            res.coverage.add("op:jalr")
        elif opcode == 0b1100011:  # BRANCH
            taken = False
            bname = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}.get(funct3, "b?")
            if funct3 == 0:
                taken = rs1_val == rs2_val
            elif funct3 == 1:
                taken = rs1_val != rs2_val
            elif funct3 == 4:
                taken = _s32(rs1_val) < _s32(rs2_val)
            elif funct3 == 5:
                taken = _s32(rs1_val) >= _s32(rs2_val)
            elif funct3 == 6:
                taken = rs1_val < rs2_val
            elif funct3 == 7:
                taken = rs1_val >= rs2_val
            res.coverage.add(f"branch:{bname}:{'taken' if taken else 'not_taken'}")
            if taken:
                next_pc = (pc + imm_b) & MASK32
        elif opcode == 0b0000011 and funct3 == 0b010:  # LW
            addr = (rs1_val + imm_i) & MASK32
            rd_we = True
            rd_val = dmem[(addr >> 2) & 0xFF] & MASK32
            cur_load_rd = rd
            res.coverage.add("op:lw")
        elif opcode == 0b0100011 and funct3 == 0b010:  # SW
            addr = (rs1_val + imm_s) & MASK32
            dmem[(addr >> 2) & 0xFF] = rs2_val
            res.coverage.add("op:sw")
        elif opcode == 0b0010011:  # OP-IMM
            rd_we = True
            imm_u32 = imm_i & MASK32
            if funct3 == 0:
                rd_val = (rs1_val + imm_u32) & MASK32
                res.coverage.add("op:addi")
            elif funct3 == 2:
                rd_val = 1 if _s32(rs1_val) < _s32(imm_u32) else 0
                res.coverage.add("op:slti")
            elif funct3 == 3:
                rd_val = 1 if rs1_val < imm_u32 else 0
                res.coverage.add("op:sltiu")
                if (_s32(rs1_val) < _s32(imm_u32)) != (rs1_val < imm_u32):
                    res.coverage.add("edge:sltiu_sign_diff")
            elif funct3 == 4:
                rd_val = rs1_val ^ imm_u32
                res.coverage.add("op:xori")
            elif funct3 == 6:
                rd_val = rs1_val | imm_u32
                res.coverage.add("op:ori")
            elif funct3 == 7:
                rd_val = rs1_val & imm_u32
                res.coverage.add("op:andi")
            elif funct3 == 1:
                rd_val = (rs1_val << (imm_i & 0x1F)) & MASK32
                res.coverage.add("op:slli")
            elif funct3 == 5:
                sh = imm_i & 0x1F
                if funct7 & 0x20:
                    rd_val = (_s32(rs1_val) >> sh) & MASK32
                    res.coverage.add("op:srai")
                else:
                    rd_val = (rs1_val >> sh) & MASK32
                    res.coverage.add("op:srli")
        elif opcode == 0b0110011:  # OP / RV32M
            rd_we = True
            if funct7 == 0b0000001:  # RV32M extension
                s1, s2 = _s32(rs1_val), _s32(rs2_val)
                u1, u2 = rs1_val & MASK32, rs2_val & MASK32
                if funct3 == 0:  # MUL
                    rd_val = (u1 * u2) & MASK32
                    res.coverage.add("op:mul")
                elif funct3 == 1:  # MULH (signed x signed, high 32)
                    rd_val = ((s1 * s2) >> 32) & MASK32
                    res.coverage.add("op:mulh")
                elif funct3 == 2:  # MULHSU (signed x unsigned, high 32)
                    rd_val = ((s1 * u2) >> 32) & MASK32
                    res.coverage.add("op:mulhsu")
                elif funct3 == 3:  # MULHU (unsigned x unsigned, high 32)
                    rd_val = ((u1 * u2) >> 32) & MASK32
                    res.coverage.add("op:mulhu")
                elif funct3 == 4:  # DIV (RISC-V truncates toward zero)
                    if u2 == 0:
                        rd_val = MASK32
                        res.coverage.add("edge:div_by_zero")
                    elif u1 == 0x80000000 and u2 == MASK32:
                        rd_val = 0x80000000
                        res.coverage.add("edge:div_overflow")
                    else:
                        q = abs(s1) // abs(s2)
                        rd_val = (-q if (s1 < 0) ^ (s2 < 0) else q) & MASK32
                    res.coverage.add("op:div")
                elif funct3 == 5:  # DIVU
                    if u2 == 0:
                        rd_val = MASK32
                        res.coverage.add("edge:divu_by_zero")
                    else:
                        rd_val = (u1 // u2) & MASK32
                    res.coverage.add("op:divu")
                elif funct3 == 6:  # REM
                    if u2 == 0:
                        rd_val = u1
                        res.coverage.add("edge:rem_by_zero")
                    elif u1 == 0x80000000 and u2 == MASK32:
                        rd_val = 0
                        res.coverage.add("edge:rem_overflow")
                    else:
                        r = abs(s1) % abs(s2)
                        rd_val = (-r if s1 < 0 else r) & MASK32
                    res.coverage.add("op:rem")
                elif funct3 == 7:  # REMU
                    if u2 == 0:
                        rd_val = u1
                        res.coverage.add("edge:remu_by_zero")
                    else:
                        rd_val = (u1 % u2) & MASK32
                    res.coverage.add("op:remu")
            elif funct3 == 0:
                if funct7 & 0x20:
                    rd_val = (rs1_val - rs2_val) & MASK32
                    res.coverage.add("op:sub")
                else:
                    rd_val = (rs1_val + rs2_val) & MASK32
                    res.coverage.add("op:add")
            elif funct3 == 1:
                rd_val = (rs1_val << (rs2_val & 0x1F)) & MASK32
                res.coverage.add("op:sll")
            elif funct3 == 2:
                rd_val = 1 if _s32(rs1_val) < _s32(rs2_val) else 0
                res.coverage.add("op:slt")
            elif funct3 == 3:
                rd_val = 1 if rs1_val < rs2_val else 0
                res.coverage.add("op:sltu")
                if (_s32(rs1_val) < _s32(rs2_val)) != (rs1_val < rs2_val):
                    res.coverage.add("edge:sltu_sign_diff")
            elif funct3 == 4:
                rd_val = rs1_val ^ rs2_val
                res.coverage.add("op:xor")
            elif funct3 == 5:
                sh = rs2_val & 0x1F
                if funct7 & 0x20:
                    rd_val = (_s32(rs1_val) >> sh) & MASK32
                    res.coverage.add("op:sra")
                else:
                    rd_val = (rs1_val >> sh) & MASK32
                    res.coverage.add("op:srl")
            elif funct3 == 6:
                rd_val = rs1_val | rs2_val
                res.coverage.add("op:or")
            elif funct3 == 7:
                rd_val = rs1_val & rs2_val
                res.coverage.add("op:and")
        elif opcode == 0b1110011 and insn == 0x00100073:  # EBREAK
            res.commits.append(CommitEvent(pc=pc, insn=insn, rd_we=False, rd=rd, val=0))
            res.halted = True
            res.cycles = step + 1
            return res

        eff_we = rd_we and (rd != 0)
        eff_val = (rd_val & MASK32) if rd != 0 else 0
        res.commits.append(CommitEvent(pc=pc, insn=insn, rd_we=eff_we, rd=rd, val=eff_val))

        if eff_we:
            regs[rd] = eff_val
        prev_load_rd = cur_load_rd
        pc = next_pc
        res.cycles = step + 1

    return res
