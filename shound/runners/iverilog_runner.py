"""Stage 1 runner: real RTL simulation via Icarus Verilog (iverilog + vvp)."""
from __future__ import annotations
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from shound.asm import write_hex
from shound.golden import CommitEvent, RunResult
from shound.runners.base import TargetRunner


class IcarusRunner(TargetRunner):
    name = "iverilog"

    def __init__(self, rtl_dir: Path, defines: Optional[List[str]] = None) -> None:
        self.rtl_dir = Path(rtl_dir)
        self.defines = list(defines or [])
        self._tmpdir = tempfile.TemporaryDirectory(prefix="shound_ivl_")
        self._sim_bin = Path(self._tmpdir.name) / "sim.vvp"
        self._hex_file = Path(self._tmpdir.name) / "prog.hex"
        self._prepared = False

    def prepare(self) -> None:
        cmd = ["iverilog", "-g2012", "-o", str(self._sim_bin)]
        for d in self.defines:
            cmd.append(f"-D{d}")
        cmd.extend([
            str(self.rtl_dir / "rv32i_cpu.v"),
            str(self.rtl_dir / "tb_rv32i.v"),
        ])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"iverilog compile failed:\n{proc.stderr}\n{proc.stdout}")
        self._prepared = True

    def run(self, words: List[int], max_cycles: int = 200) -> RunResult:
        if not self._prepared:
            self.prepare()
        write_hex(words, str(self._hex_file))
        cmd = [
            "vvp",
            str(self._sim_bin),
            f"+HEX={self._hex_file}",
            f"+MAX_CYCLES={max_cycles}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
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
