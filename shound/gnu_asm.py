"""Real GNU RISC-V RV32IMC assembler & ELF/hex builder (riscv64-unknown-elf-as + ld)."""
from __future__ import annotations
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

LINKER_SCRIPT = """ENTRY(_start)
SECTIONS
{
  . = 0x00010000;
  .text : { *(.text*) }
  . = 0x00020000;
  .data : {
    *(.data*)
    . = . + 1024;
  }
}
"""


@dataclass
class AssembledProgram:
    asm_lines: List[str]
    elf_bytes: bytes
    text_words: List[int]
    text_bytes: bytes


def assemble_rv32imc(asm_lines: List[str]) -> AssembledProgram:
    """Assemble RV32IMC assembly into an ELF (text=0x10000, data=0x20000) + words for RTL IMEM."""
    body = "\n".join("  " + ln if not ln.strip().endswith(":") else ln for ln in asm_lines)
    # Initialize x2 (sp) = 0 so QEMU and RTL start with identical architectural registers
    # when programs don't touch sp, and exit cleanly via Linux ecall (a7=93).
    src = (
        ".section .text\n"
        ".globl _start\n"
        "_start:\n"
        f"{body}\n"
        "  addi a7, zero, 93\n"
        "  addi a0, zero, 0\n"
        "  ecall\n"
        ".section .data\n"
        "  .zero 1024\n"
    )

    with tempfile.TemporaryDirectory(prefix="shound_gas_") as d:
        td = Path(d)
        s_path = td / "prog.s"
        o_path = td / "prog.o"
        elf_path = td / "prog.elf"
        bin_path = td / "prog.bin"

        s_path.write_text(src, encoding="utf-8")

        p_as = subprocess.run(
            ["riscv64-unknown-elf-as", "-march=rv32imc", "-mabi=ilp32", str(s_path), "-o", str(o_path)],
            capture_output=True, text=True, check=False,
        )
        if p_as.returncode != 0:
            raise ValueError(f"GNU as failed: {p_as.stderr.strip()}")

        p_ld = subprocess.run(
            ["riscv64-unknown-elf-ld", "-m", "elf32lriscv", "-Ttext=0x100000", "-Tdata=0x200000", str(o_path), "-o", str(elf_path)],
            capture_output=True, text=True, check=False,
        )
        if p_ld.returncode != 0:
            raise ValueError(f"GNU ld failed: {p_ld.stderr.strip()}")

        subprocess.run(
            ["riscv64-unknown-elf-objcopy", "-O", "binary", "--only-section=.text", str(elf_path), str(bin_path)],
            capture_output=True, text=True, check=True,
        )

        raw = bin_path.read_bytes()
        # Pad to 4-byte boundary for 32-bit word IMEM
        if len(raw) % 4 != 0:
            raw += b"\x00" * (4 - (len(raw) % 4))
        words = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]
        return AssembledProgram(
            asm_lines=list(asm_lines),
            elf_bytes=elf_path.read_bytes(),
            text_words=words,
            text_bytes=raw,
        )
