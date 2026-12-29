"""Industry-standard QEMU (`qemu-riscv32`) golden reference oracle for RV32IMC.

Runs compiled ELF in `qemu-riscv32 -d cpu,nochain -singlestep`, extracts exact
per-instruction PC + 32-register architectural deltas, and tracks real RV32IMC
functional coverage bins (I + M + C compressed + subword memory + hazards).
"""
from __future__ import annotations
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

from shound.golden import CommitEvent, RunResult

PC_RE = re.compile(r"^\s*pc\s+([0-9a-fA-F]+)")
REG_RE = re.compile(r"x(\d+)/\w+\s+([0-9a-fA-F]{8})")

# Tracked RV32IMC functional coverage universe (used for coverage % reporting)
COVERAGE_UNIVERSE = [
    "op:lui", "op:auipc", "op:jal", "op:jalr",
    "op:beq", "op:bne", "op:blt", "op:bge", "op:bltu", "op:bgeu",
    "op:lb", "op:lh", "op:lw", "op:lbu", "op:lhu",
    "op:sb", "op:sh", "op:sw",
    "op:addi", "op:slti", "op:sltiu", "op:xori", "op:ori", "op:andi", "op:slli", "op:srli", "op:srai",
    "op:add", "op:sub", "op:sll", "op:slt", "op:sltu", "op:xor", "op:srl", "op:sra", "op:or", "op:and",
    "op:mul", "op:mulh", "op:mulhsu", "op:mulhu", "op:div", "op:divu", "op:rem", "op:remu",
    "isa:compressed_16bit", "isa:unaligned_2byte_pc",
    "hazard:raw_dist1", "hazard:x0_dest",
]


def _classify_coverage(text_bytes: bytes, base_pc: int, commits: List[CommitEvent], coverage: Set[str]) -> None:
    """Decode committed 16-bit C and 32-bit I/M instructions at each PC for coverage tracking."""
    prev_rd = -1
    for ev in commits:
        off = ev.pc - base_pc
        if off < 0 or off + 2 > len(text_bytes):
            continue
        lo16 = int.from_bytes(text_bytes[off:off + 2], "little")
        if (lo16 & 0x3) != 0x3:
            # 16-bit compressed RV32C instruction!
            coverage.add("isa:compressed_16bit")
            if (ev.pc & 0x2) != 0:
                coverage.add("isa:unaligned_2byte_pc")
            if ev.rd_we and ev.rd == prev_rd:
                coverage.add("hazard:raw_dist1")
            prev_rd = ev.rd if ev.rd_we else -1
            continue

        if off + 4 > len(text_bytes):
            continue
        insn = int.from_bytes(text_bytes[off:off + 4], "little")
        op = insn & 0x7F
        rd = (insn >> 7) & 0x1F
        f3 = (insn >> 12) & 0x7
        rs1 = (insn >> 15) & 0x1F
        rs2 = (insn >> 20) & 0x1F
        f7 = (insn >> 25) & 0x7F

        if (ev.pc & 0x2) != 0:
            coverage.add("isa:unaligned_2byte_pc")
        if rd == 0 and op in (0b0110111, 0b0010111, 0b0010011, 0b0110011, 0b0000011):
            coverage.add("hazard:x0_dest")
        if prev_rd > 0 and (rs1 == prev_rd or (op in (0b0110011, 0b0100011, 0b1100011) and rs2 == prev_rd)):
            coverage.add("hazard:raw_dist1")

        if op == 0b0110111: coverage.add("op:lui")
        elif op == 0b0010111: coverage.add("op:auipc")
        elif op == 0b1101111: coverage.add("op:jal")
        elif op == 0b1100111: coverage.add("op:jalr")
        elif op == 0b1100011:
            b = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}.get(f3)
            if b: coverage.add(f"op:{b}")
        elif op == 0b0000011:
            l = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}.get(f3)
            if l: coverage.add(f"op:{l}")
        elif op == 0b0100011:
            s = {0: "sb", 1: "sh", 2: "sw"}.get(f3)
            if s: coverage.add(f"op:{s}")
        elif op == 0b0010011:
            ia = {0: "addi", 2: "slti", 3: "sltiu", 4: "xori", 6: "ori", 7: "andi", 1: "slli"}.get(f3)
            if f3 == 5:
                ia = "srai" if (f7 & 0x20) else "srli"
            if ia: coverage.add(f"op:{ia}")
        elif op == 0b0110011:
            if f7 == 0b0000001:
                m = {0: "mul", 1: "mulh", 2: "mulhsu", 3: "mulhu", 4: "div", 5: "divu", 6: "rem", 7: "remu"}.get(f3)
                if m: coverage.add(f"op:{m}")
            else:
                r = {1: "sll", 2: "slt", 3: "sltu", 4: "xor", 6: "or", 7: "and"}.get(f3)
                if f3 == 0: r = "sub" if (f7 & 0x20) else "add"
                elif f3 == 5: r = "sra" if (f7 & 0x20) else "srl"
                if r: coverage.add(f"op:{r}")

        prev_rd = rd if ev.rd_we else -1


def run_qemu_oracle(elf_bytes: bytes, text_bytes: bytes, base_pc: int = 0x100000, max_steps: int = 400) -> RunResult:
    """Execute ELF under `qemu-riscv32 -d cpu,nochain -singlestep` and return CommitEvents."""
    import os
    res = RunResult()
    with tempfile.TemporaryDirectory(prefix="shound_qemu_") as d:
        elf_path = Path(d) / "prog.elf"
        elf_path.write_bytes(elf_bytes)
        os.chmod(elf_path, 0o755)
        proc = subprocess.run(
            ["qemu-riscv32", "-d", "cpu,nochain", "-one-insn-per-tb", str(elf_path)],
            capture_output=True, text=True, timeout=10, check=False,
        )

    states: List[Dict[int, int]] = []
    pcs: List[int] = []
    cur_regs: Dict[int, int] = {}
    cur_pc: int | None = None

    for line in proc.stderr.splitlines():
        m_pc = PC_RE.match(line)
        if m_pc:
            if cur_pc is not None and len(cur_regs) >= 32:
                pcs.append(cur_pc)
                states.append(cur_regs)
                if len(pcs) > max_steps:
                    break
            cur_pc = int(m_pc.group(1), 16)
            cur_regs = {}
            continue
        if cur_pc is not None:
            for r_s, v_s in REG_RE.findall(line):
                cur_regs[int(r_s)] = int(v_s, 16)

    if cur_pc is not None and len(cur_regs) >= 32 and len(pcs) <= max_steps:
        pcs.append(cur_pc)
        states.append(cur_regs)

    if not pcs:
        res.error = f"qemu-riscv32 produced no trace (rc={proc.returncode}): {proc.stderr[:200]}"
        return res

    # Convert consecutive CPU snapshots into per-instruction CommitEvents
    # Stop right BEFORE the final `ecall` (0x00000073) so both QEMU and RTL stop at the exact same point.
    for i in range(len(pcs)):
        pc = pcs[i]
        off = pc - base_pc
        insn = 0
        if 0 <= off and off + 2 <= len(text_bytes):
            lo16 = int.from_bytes(text_bytes[off:off + 2], "little")
            if (lo16 & 0x3) != 0x3:
                insn = lo16
            elif off + 4 <= len(text_bytes):
                insn = int.from_bytes(text_bytes[off:off + 4], "little")

        if insn == 0x00000073:  # ECALL epilogue
            res.halted = True
            break

        rd_we = False
        rd = 0
        val = 0
        if i + 1 < len(states):
            s_before = states[i]
            s_after = states[i + 1]
            for reg_idx in range(1, 32):
                if s_after.get(reg_idx) != s_before.get(reg_idx):
                    rd_we = True
                    rd = reg_idx
                    val = s_after[reg_idx]
                    break

        res.commits.append(CommitEvent(pc=pc, insn=insn, rd_we=rd_we, rd=rd, val=val))

    res.cycles = len(res.commits)
    _classify_coverage(text_bytes, base_pc, res.commits, res.coverage)
    return res
