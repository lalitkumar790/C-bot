"""Pluggable target runner interface (Stage 1 Sim -> Stage 2 FPGA/OpenOCD -> Stage 3 Live Silicon)."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List

from shound.golden import RunResult


class TargetRunner(ABC):
    """Any target (Verilator, Icarus Verilog, QEMU, FPGA over JTAG/UART, real silicon) implements this."""

    name: str = "base"

    @abstractmethod
    def prepare(self) -> None:
        """Compile RTL or connect/reset hardware probe."""

    @abstractmethod
    def run(self, words: List[int], max_cycles: int = 200) -> RunResult:
        """Load program words into target memory (RAM/IMEM), execute, and return commit trace."""

    def close(self) -> None:
        """Release hardware connections or temp files."""
