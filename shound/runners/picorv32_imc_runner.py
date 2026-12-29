"""High-yield runner: YosysHQ/picorv32 with COMPRESSED_ISA=1, MUL/DIV=1, BARREL_SHIFTER=1,
TWO_CYCLE_ALU=1, TWO_CYCLE_COMPARE=1, and random mem_ready stalls.
"""
from __future__ import annotations
import json
import subprocess
import tempfile
from pathlib import Path
from typing import List

from shound.asm import write_hex
from shound.golden import CommitEvent, RunResult
from shound.runners.base import TargetRunner


class PicoRV32IMCRunner(TargetRunner):
    name = "picorv32-imc-iverilog"

    def __init__(self, root_dir: Path, stall_pct: int = 25, seed: int = 42) -> None:
        self.root_dir = Path(root_dir)
        self.stall_pct = stall_pct
        self.seed = seed
        self.picorv32_v = self.root_dir / "third_party" / "picorv32" / "picorv32.v"
        self.tb_v = self.root_dir / "rtl" / "tb_picorv32_imc.v"
        self._tmpdir = tempfile.TemporaryDirectory(prefix="shound_pico_imc_")
        self._sim_bin = Path(self._tmpdir.name) / "pico_imc.vvp"
        self._hex_file = Path(self._tmpdir.name) / "prog.hex"
        self._prepared = False

    def prepare(self) -> None:
        cmd = [
            "iverilog",
            "-g2012",
            "-DRISCV_FORMAL",
            "-o", str(self._sim_bin),
            str(self.picorv32_v),
            str(self.tb_v),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"picorv32_imc compile failed:\n{proc.stderr}\n{proc.stdout}")
        self._prepared = True

    def run(self, words: List[int], max_cycles: int = 8000) -> RunResult:
        if not self._prepared:
            self.prepare()
        write_hex(words, str(self._hex_file))
        cmd = [
            "vvp",
            str(self._sim_bin),
            f"+HEX={self._hex_file}",
            f"+MAX_CYCLES={max(max_cycles, 4000)}",
            f"+STALL_PCT={self.stall_pct}",
            f"+SEED={self.seed}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        res = RunResult()
        if proc.returncode != 0:
            res.error = proc.stderr.strip() or f"vvp exited {proc.returncode}"
            return res

        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if evt.get("type") == "commit":
                res.commits.append(
                    CommitEvent(
                        pc=int(evt["pc"]),
                        insn=int(evt["insn"], 16),
                        rd_we=bool(evt["rd_we"]),
                        rd=int(evt["rd"]),
                        val=int(evt["val"], 16),
                    )
                )
            elif evt.get("type") == "end":
                res.halted = bool(evt["halted"])
                res.cycles = int(evt["cycles"])
            elif "error" in evt:
                res.error = str(evt["error"])
        return res

    def close(self) -> None:
        self._tmpdir.cleanup()
