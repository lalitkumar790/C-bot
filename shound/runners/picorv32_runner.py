"""Stage 1 real-core runner: YosysHQ/picorv32 via Icarus Verilog + native RVFI commit trace."""
from __future__ import annotations
import json
import subprocess
import tempfile
from pathlib import Path
from typing import List

from shound.asm import write_hex
from shound.golden import CommitEvent, RunResult
from shound.runners.base import TargetRunner


class PicoRV32Runner(TargetRunner):
    name = "picorv32-iverilog"

    def __init__(self, root_dir: Path, stall_pct: int = 0, seed: int = 42) -> None:
        self.root_dir = Path(root_dir)
        self.stall_pct = stall_pct
        self.seed = seed
        self.picorv32_v = self.root_dir / "third_party" / "picorv32" / "picorv32.v"
        self.tb_v = self.root_dir / "rtl" / "tb_picorv32.v"
        self._tmpdir = tempfile.TemporaryDirectory(prefix="shound_pico_")
        self._sim_bin = Path(self._tmpdir.name) / "pico.vvp"
        self._hex_file = Path(self._tmpdir.name) / "prog.hex"
        self._prepared = False

    def prepare(self) -> None:
        if not self.picorv32_v.exists():
            raise FileNotFoundError(f"PicoRV32 RTL not found at {self.picorv32_v}")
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
            raise RuntimeError(f"picorv32 compile failed:\n{proc.stderr}\n{proc.stdout}")
        self._prepared = True

    def run(self, words: List[int], max_cycles: int = 4000) -> RunResult:
        if not self._prepared:
            self.prepare()
        write_hex(words, str(self._hex_file))
        # MUL/DIV take up to ~40 cycles each; random mem_ready stalls amplify cycle count.
        budget = max(max_cycles * 25, 3000)
        cmd = [
            "vvp",
            str(self._sim_bin),
            f"+HEX={self._hex_file}",
            f"+MAX_CYCLES={budget}",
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
