"""Differential trace comparator between Golden ISA model and DUT (RTL / FPGA / silicon)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

from shound.golden import CommitEvent, RunResult


@dataclass
class Mismatch:
    step: int
    kind: str  # "error" | "halt" | "length" | "pc" | "insn" | "rd_we" | "rd" | "val"
    golden: Optional[CommitEvent]
    dut: Optional[CommitEvent]
    detail: str

    def signature(self) -> str:
        """Short bug fingerprint for deduplicating failures across test campaigns."""
        if self.golden and self.dut:
            opcode = self.golden.insn & 0x7F
            funct3 = (self.golden.insn >> 12) & 0x7
            return f"{self.kind}:op={opcode:#04x}:f3={funct3}"
        return f"{self.kind}:global"

    def to_dict(self) -> Dict:
        return {
            "step": self.step,
            "kind": self.kind,
            "signature": self.signature(),
            "detail": self.detail,
            "golden": self.golden.to_dict() if self.golden else None,
            "dut": self.dut.to_dict() if self.dut else None,
        }


def compare_traces(golden: RunResult, dut: RunResult) -> Optional[Mismatch]:
    if dut.error:
        return Mismatch(step=0, kind="error", golden=None, dut=None, detail=dut.error)

    shadow_regs = [0] * 32
    n = min(len(golden.commits), len(dut.commits))
    for i in range(n):
        g = golden.commits[i]
        d = dut.commits[i]
        if g.pc != d.pc:
            return Mismatch(
                step=i, kind="pc", golden=g, dut=d,
                detail=f"PC mismatch at step {i}: golden={g.pc:#x} dut={d.pc:#x} (wrong-path / branch bug?)",
            )
        if g.insn != d.insn:
            return Mismatch(
                step=i, kind="insn", golden=g, dut=d,
                detail=f"INSN mismatch at step {i}: golden=0x{g.insn:08x} dut=0x{d.insn:08x}",
            )
        if g.rd_we != d.rd_we:
            # QEMU detects register writes via architectural state delta; overwriting a register
            # with the exact value it already holds (or writing x0) produces no delta in QEMU.
            noop_write = (not g.rd_we) and d.rd_we and (d.rd == 0 or shadow_regs[d.rd] == d.val)
            if not noop_write:
                return Mismatch(
                    step=i, kind="rd_we", golden=g, dut=d,
                    detail=f"rd_we mismatch at step {i}: golden={int(g.rd_we)} dut={int(d.rd_we)}",
                )
        if g.rd_we and (g.rd != d.rd):
            return Mismatch(
                step=i, kind="rd", golden=g, dut=d,
                detail=f"rd mismatch at step {i}: golden=x{g.rd} dut=x{d.rd}",
            )
        if g.rd_we and (g.val != d.val):
            return Mismatch(
                step=i, kind="val", golden=g, dut=d,
                detail=f"Value mismatch at step {i} (x{g.rd}): golden=0x{g.val:08x} dut=0x{d.val:08x}",
            )
        if d.rd_we and d.rd != 0:
            shadow_regs[d.rd] = d.val

    if len(golden.commits) != len(dut.commits):
        return Mismatch(
            step=n, kind="length", golden=None, dut=None,
            detail=f"Trace length mismatch: golden={len(golden.commits)} dut={len(dut.commits)}",
        )
    if golden.halted != dut.halted:
        return Mismatch(
            step=n, kind="halt", golden=None, dut=None,
            detail=f"Halt mismatch: golden={golden.halted} dut={dut.halted}",
        )
    return None
