# Hardware Bug-Hunting & Responsible Reporting Guide

`silicon-hound` now runs against **both** our toy core (`--target toy`, with Red vs. Blue live patching) and the **real open-source `YosysHQ/picorv32` RISC-V processor** (`--target picorv32`).

Here is how to push this from a working demo to **finding real bugs in real hardware architectures** and reporting them properly.

---

## 1. Where Real Bugs Actually Hide (Best Targets)

Mature, tiny cores like `picorv32` have been formally checked for years, so their basic RV32I ALU math is rock-solid. Real bugs live in **newer, more complex, or edge-case features**:

| Target Tier | Examples | High-Yield Bug Classes |
| :--- | :--- | :--- |
| **New / Active Open-Source RISC-V Cores** | `Ibex`, `CVA6` (Ariane), `CV32E40P`, `VexRiscv`, `SERV`, `Hazard3`, `Kronos` | CSR reads/writes, `M`/`S`/`U` privilege escalation, interrupt + branch races, PMP (Physical Memory Protection), misaligned load/store, debug mode |
| **Extensions & Coprocessors** | `RVC` (compressed 16-bit), `M` (mul/div), `A` (atomics), `F`/`D` (float), Vector (`RVV`), Crypto | Signed overflow (`INT_MIN / -1`), LR/SC atomics under interrupts, illegal encoding decode gaps |
| **Buses, Caches & SoCs** | AXI / Wishbone / TileLink bridges, I-cache / D-cache, DMA, bootloaders | Coherency bugs, deadlocks under random backpressure (`mem_ready` stalls), MMIO side effects |
| **Student / Startup / Custom Cores** | GitHub search: `rv32i verilog`, `risc-v pipeline` | Forwarding hazards, branch flush bugs, shift signedness (like the real `SRA` bug `silicon-hound` caught on run #1!) |
| **Physical Hardware (HIL)** | ESP32-C3/C6, Tang Nano (FPGA), RP2350 | Errata hunting, timing/clock-domain glitches, side-channel timing leaks, brownout/fault behavior |

---

## 2. How to Turn a Mismatch Into a Real, Reportable Bug

Before filing an issue upstream, run this **4-step checklist**:

1. **Rule out your own testbench & golden model first.**
   Check whether the difference is just a tracing convention (for example, `picorv32` asserts `trap` on `EBREAK` without asserting `rvfi_valid` on the final cycle).
2. **Cross-check against a standard golden simulator.**
   Once you expand beyond our subset, compare against **`Spike`**, **`SAIL`**, or **`riscv-tests` / `RISCOF`** architectural compliance suites.
3. **Minimize the reproducer.**
   `silicon-hound` already shrinks failing assembly down to the shortest sequence (`minimized_asm`). A 3–6 line assembly reproducer is pure gold for chip maintainers.
4. **Capture waveform evidence (optional `.vcd`).**
   Add `$dumpfile("bug.vcd"); $dumpvars(0, tb_picorv32);` to your testbench and attach the exact cycle/signal mismatch so maintainers can verify in seconds.

---

## 3. How to Report Bugs Responsibly

- **Functional / non-security bugs** (wrong math, pipeline stall, hang, illegal instruction quirk):
  Open a clear **GitHub Issue** on the core's repo containing:
  1. Commit hash & core parameters (e.g., `BARREL_SHIFTER=0`, `COMPRESSED_ISA=1`).
  2. Minimal assembly reproducer (`minimized_asm`).
  3. Expected (ISA spec / Spike) vs. Actual (DUT trace / cycle).
  4. Optional suggested fix or SystemVerilog Assertion (`blue_assertions.sv`).
- **Security vulnerabilities** (privilege bypass, PMP/memory isolation leak, speculative/side-channel leak, DoS/lockup from unprivileged code):
  **Do NOT post publicly first.** Use the repo's **private Security Advisory** tab on GitHub (or `SECURITY.md` contact) for coordinated disclosure. Many funded projects (e.g., **OpenTitan**, **Google/lowRISC Ibex**, major chip vendors) also run formal bug bounty programs.
- **Legal rule of thumb:** Always test open-source RTL, your own simulators, or **dedicated physical dev boards you own**.

---

## 4. Connecting Your `SLMinferenceEngine` (Red + Blue Training Loop)

1. Serve your small model with an OpenAI-compatible `/v1/chat/completions` endpoint (e.g. `http://localhost:8080`).
2. Run:
   ```bash
   python3 -m shound --duel --steps 50 --slm-url http://localhost:8080 --slm-model my-slm
   ```
3. Collect verifiable-reward training examples from `reports/duel_dataset.jsonl` (both `role: "red"` and `role: "blue"` entries) and fine-tune via SFT / LoRA / GRPO.
4. Repeat against harder targets (`picorv32` with `ENABLE_MUL`/`ENABLE_DIV`/`COMPRESSED_ISA`, then `Ibex`, then FPGA over OpenOCD/UART).
