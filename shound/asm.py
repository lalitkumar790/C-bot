"""Zero-dependency RV32I mini-assembler (subset matching rtl/rv32i_cpu.v)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

REG_MAP: Dict[str, int] = {f"x{i}": i for i in range(32)}
REG_MAP.update({
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7,
    "s0": 8, "fp": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15, "a6": 16, "a7": 17,
    "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23, "s8": 24, "s9": 25,
    "s10": 26, "s11": 27,
    "t3": 28, "t4": 29, "t5": 30, "t6": 31,
})

R_TYPE: Dict[str, Tuple[int, int]] = {
    "add":  (0b000, 0b0000000),
    "sub":  (0b000, 0b0100000),
    "sll":  (0b001, 0b0000000),
    "slt":  (0b010, 0b0000000),
    "sltu": (0b011, 0b0000000),
    "xor":  (0b100, 0b0000000),
    "srl":  (0b101, 0b0000000),
    "sra":  (0b101, 0b0100000),
    "or":     (0b110, 0b0000000),
    "and":    (0b111, 0b0000000),
    # RV32M multiply / divide / remainder extension
    "mul":    (0b000, 0b0000001),
    "mulh":   (0b001, 0b0000001),
    "mulhsu": (0b010, 0b0000001),
    "mulhu":  (0b011, 0b0000001),
    "div":    (0b100, 0b0000001),
    "divu":   (0b101, 0b0000001),
    "rem":    (0b110, 0b0000001),
    "remu":   (0b111, 0b0000001),
}

I_ALU: Dict[str, int] = {
    "addi":  0b000,
    "slti":  0b010,
    "sltiu": 0b011,
    "xori":  0b100,
    "ori":   0b110,
    "andi":  0b111,
}

I_SHIFT: Dict[str, Tuple[int, int]] = {
    "slli": (0b001, 0b0000000),
    "srli": (0b101, 0b0000000),
    "srai": (0b101, 0b0100000),
}

B_TYPE: Dict[str, int] = {
    "beq":  0b000,
    "bne":  0b001,
    "blt":  0b100,
    "bge":  0b101,
    "bltu": 0b110,
    "bgeu": 0b111,
}


def _reg(tok: str) -> int:
    t = tok.strip().lower()
    if t not in REG_MAP:
        raise ValueError(f"Unknown register: {tok!r}")
    return REG_MAP[t]


def _imm(tok: str, bits: int, signed: bool = True) -> int:
    val = int(tok.strip(), 0)
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    if not (lo <= val <= hi):
        raise ValueError(f"Immediate {val} out of range [{lo}, {hi}] for {bits}-bit field")
    return val & ((1 << bits) - 1)


def _parse_mem_op(tok: str) -> Tuple[int, int]:
    # Format: imm(reg)
    tok = tok.strip()
    if "(" not in tok or not tok.endswith(")"):
        raise ValueError(f"Expected imm(reg), got {tok!r}")
    imm_s, reg_s = tok[:-1].split("(", 1)
    imm = int(imm_s, 0) if imm_s.strip() else 0
    return _imm_checked(imm, 12), _reg(reg_s)


def _imm_checked(val: int, bits: int) -> int:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not (lo <= val <= hi):
        raise ValueError(f"Immediate {val} out of range [{lo}, {hi}]")
    return val & ((1 << bits) - 1)


def _enc_r(funct7: int, rs2: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((funct7 & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode


def _enc_i(imm12: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((imm12 & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode


def _enc_s(imm12: int, rs2: int, rs1: int, funct3: int, opcode: int) -> int:
    im = imm12 & 0xFFF
    return (((im >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((im & 0x1F) << 7) | opcode


def _enc_b(offset: int, rs2: int, rs1: int, funct3: int, opcode: int) -> int:
    if offset & 1:
        raise ValueError(f"Branch offset must be even, got {offset}")
    im = _imm_checked(offset, 13)
    return (((im >> 12) & 1) << 31) | (((im >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (((im >> 1) & 0xF) << 8) | (((im >> 11) & 1) << 7) | opcode


def _enc_u(imm20: int, rd: int, opcode: int) -> int:
    return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | opcode


def _enc_j(offset: int, rd: int, opcode: int) -> int:
    if offset & 1:
        raise ValueError(f"JAL offset must be even, got {offset}")
    im = _imm_checked(offset, 21)
    return (((im >> 20) & 1) << 31) | (((im >> 1) & 0x3FF) << 21) | (((im >> 11) & 1) << 20) | (((im >> 12) & 0xFF) << 12) | (rd << 7) | opcode


def assemble(lines: List[str], append_ebreak: bool = True) -> List[int]:
    """Assemble a list of RV32I assembly lines (supports labels, '#' or '//' comments)."""
    labels: Dict[str, int] = {}
    parsed: List[Tuple[int, str]] = []
    pc = 0

    for raw in lines:
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        if not line:
            continue
        while ":" in line:
            label, rest = line.split(":", 1)
            labels[label.strip()] = pc
            line = rest.strip()
        if not line:
            continue
        parsed.append((pc, line))
        pc += 4

    words: List[int] = []
    for cur_pc, line in parsed:
        parts = line.replace(",", " ").split()
        mn = parts[0].lower()
        ops = parts[1:]

        if mn == "nop":
            words.append(0x00000013)
        elif mn == "ebreak":
            words.append(0x00100073)
        elif mn in R_TYPE:
            f3, f7 = R_TYPE[mn]
            words.append(_enc_r(f7, _reg(ops[2]), _reg(ops[1]), f3, _reg(ops[0]), 0b0110011))
        elif mn in I_ALU:
            words.append(_enc_i(_imm(ops[2], 12), _reg(ops[1]), I_ALU[mn], _reg(ops[0]), 0b0010011))
        elif mn in I_SHIFT:
            f3, f7 = I_SHIFT[mn]
            shamt = _imm(ops[2], 5, signed=False)
            words.append(_enc_r(f7, shamt, _reg(ops[1]), f3, _reg(ops[0]), 0b0010011))
        elif mn == "lw":
            imm, rs1 = _parse_mem_op(ops[1])
            words.append(_enc_i(imm, rs1, 0b010, _reg(ops[0]), 0b0000011))
        elif mn == "sw":
            imm, rs1 = _parse_mem_op(ops[1])
            words.append(_enc_s(imm, _reg(ops[0]), rs1, 0b010, 0b0100011))
        elif mn in B_TYPE:
            target = labels[ops[2]] if ops[2] in labels else cur_pc + int(ops[2], 0)
            words.append(_enc_b(target - cur_pc, _reg(ops[1]), _reg(ops[0]), B_TYPE[mn], 0b1100011))
        elif mn == "lui":
            val = int(ops[1], 0) & 0xFFFFF
            words.append(_enc_u(val, _reg(ops[0]), 0b0110111))
        elif mn == "auipc":
            val = int(ops[1], 0) & 0xFFFFF
            words.append(_enc_u(val, _reg(ops[0]), 0b0010111))
        elif mn == "jal":
            rd = _reg(ops[0]) if len(ops) == 2 else 1
            tgt_tok = ops[1] if len(ops) == 2 else ops[0]
            target = labels[tgt_tok] if tgt_tok in labels else cur_pc + int(tgt_tok, 0)
            words.append(_enc_j(target - cur_pc, rd, 0b1101111))
        elif mn == "jalr":
            if len(ops) == 3:
                words.append(_enc_i(_imm(ops[2], 12), _reg(ops[1]), 0b000, _reg(ops[0]), 0b1100111))
            else:
                imm, rs1 = _parse_mem_op(ops[1])
                words.append(_enc_i(imm, rs1, 0b000, _reg(ops[0]), 0b1100111))
        else:
            raise ValueError(f"Unsupported mnemonic: {mn!r} in {line!r}")

    if append_ebreak and (not words or words[-1] != 0x00100073):
        words.append(0x00100073)
    return words


def write_hex(words: List[int], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for w in words:
            f.write(f"{w:08x}\n")
