"""Delta-debugging minimizer: shrinks a failing RV32I assembly program to a minimal reproducer."""
from __future__ import annotations
from typing import Callable, List, Optional, Tuple

from shound.asm import assemble
from shound.diff import Mismatch, compare_traces
from shound.golden import run_golden
from shound.runners.base import TargetRunner


def minimize_asm(
    lines: List[str],
    runner: TargetRunner,
    target_signature: str,
    max_cycles: int = 200,
) -> Tuple[List[str], Optional[Mismatch]]:
    """Greedily drop instructions that aren't required to trigger the same mismatch signature."""
    # Only drop label-free instructions so we don't break branch targets.
    cur = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]

    def still_fails(candidate: List[str]) -> Optional[Mismatch]:
        try:
            words = assemble(candidate, append_ebreak=True)
        except Exception:
            return None
        g = run_golden(words, max_steps=max_cycles)
        d = runner.run(words, max_cycles=max_cycles)
        mm = compare_traces(g, d)
        if mm and mm.signature() == target_signature:
            return mm
        return None

    last_mm = still_fails(cur)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur) - 1, -1, -1):
            if ":" in cur[i]:
                continue
            cand = cur[:i] + cur[i + 1:]
            if not cand:
                continue
            mm = still_fails(cand)
            if mm is not None:
                cur = cand
                last_mm = mm
                changed = True
    return cur, last_mm
