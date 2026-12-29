"""Stage 2/3 template runner: Hardware-in-the-Loop (FPGA / Dev Board) over OpenOCD + UART.

Wire this up when you attach a physical RISC-V board (e.g. Tang Nano, Artix-7, ESP32-C3/C6, RP2350):
  1. Load compiled payload words into RAM (NOT flash, to prevent wear/bricking).
  2. Reset core via JTAG/OpenOCD watchdog line.
  3. Stream commit/trap/register summary back over UART or JTAG halt dump.
"""
from __future__ import annotations
from typing import List

from shound.golden import RunResult
from shound.runners.base import TargetRunner


class OpenOCDHILRunner(TargetRunner):
    name = "openocd-hil"

    def __init__(self, openocd_cfg: str, uart_port: str = "/dev/ttyUSB0", ram_base: int = 0x20000000) -> None:
        self.openocd_cfg = openocd_cfg
        self.uart_port = uart_port
        self.ram_base = ram_base

    def prepare(self) -> None:
        raise NotImplementedError(
            "OpenOCDHILRunner is a hardware template. Connect a RISC-V FPGA/MCU board, "
            "pass its OpenOCD cfg & UART port, and implement RAM load + JTAG reset."
        )

    def run(self, words: List[int], max_cycles: int = 200) -> RunResult:
        raise NotImplementedError("Connect physical hardware to run OpenOCDHILRunner.")
