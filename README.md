# silicon-hound

Minimal, live autonomous microprocessor verification agent (Decepticon-style loop for CPU RTL & hardware-in-the-loop) designed to plug straight into a **small, local SLM inference engine**.

## Architecture

- **`rtl/rv32i_cpu.v`** — Real 2-stage pipelined RV32I Verilog core with toggleable bugs:
  - `BUG_SLTU_SIGNED`: `SLTU`/`SLTIU` mistakenly use signed comparison
  - `BUG_LOAD_USE`: `LW` result is not bypassed to the immediately following consumer instruction
  - `BUG_BRANCH_FLUSH`: Taken branch fails to flush the wrong-path sequential instruction
- **`shound/asm.py`** — Zero-dependency RV32I mini-assembler
- **`shound/golden.py`** — Golden RV32I ISA simulator with step-by-step commit trace & functional coverage tracking
- **`shound/runners/`** — Pluggable target runner interface:
  - `IcarusRunner`: live RTL simulation via `iverilog` + `vvp`
  - `OpenOCDHILRunner`: template for Stage 2/3 FPGA or physical RISC-V board over JTAG/UART (load to RAM + hardware reset)
- **`shound/diff.py`** — Differential commit-trace comparator with bug fingerprinting
- **`shound/minimizer.py`** — Delta-debugging shrinker (reduces failing assembly to a minimal reproducer)
- **`shound/brain.py`** — Structured JSON tool-calling brain:
  - `HeuristicBrain`: built-in coverage-guided planner (zero external deps)
  - `RemoteSLMBrain`: connects to any OpenAI-compatible local SLM server (`/v1/chat/completions`)
- **`shound/agent.py`** — Autonomous loop that generates tests, executes DUT vs Golden, minimizes bugs, emits SystemVerilog Assertion (SVA) hints, and saves verifiable-reward training records to `reports/slm_dataset.jsonl`
- **`shound/blue.py` & `shound/arena.py`** — **Red vs. Blue Duel Arena**: Red tries to break the chip and minimizes exploits; Blue diagnoses each breach, patches a working copy of `rv32i_cpu.v`, writes SVA + regression guards, hot-swaps the patched RTL into the live simulator, and verifies fixes against all previous regressions
- **`slm_engine/`** — Vendored minimal C11/AVX2 core of **`lalitkumar790/SLMinferenceEngine`** (`nano-ternary-lm`), training & running a **BitNet b1.58 base-3 ternary SLM** (`models/hound_planner_base3.tlm`, zero PyTorch, zero `malloc`, ~1 ms/decision)

## Run Live

```bash
# 1. Verify clean RTL (expect 0 bugs)
python3 -m shound --clean --steps 10

# 2. Run Red-only against RTL with all 3 intentional microarchitectural bugs
python3 -m shound --steps 10

# 3. Run Red vs. Blue autonomous duel (Red breaks, Blue patches & verifies live!)
python3 -m shound --duel --steps 12

# 4. Run Red vs. Blue powered by YOUR OWN BitNet b1.58 ternary SLM!
python3 -m shound --duel --ternary-slm --steps 12

# 5. Run live differential verification against the real YosysHQ/picorv32 core (RVFI)
python3 -m shound --target picorv32 --ternary-slm --steps 15 --reports-dir reports/picorv32

# 6. Or connect any external OpenAI-compatible local SLM server
python3 -m shound --duel --steps 20 --slm-url http://localhost:8080 --slm-model my-slm

# 7. Dual NodeMCU Red vs. Blue (test protocol without hardware, or connect two ESP32/ESP8266 boards)
python3 tools/nodemcu_duel_host.py --sim --rounds 16
python3 tools/nodemcu_duel_host.py --red-port /dev/ttyUSB0 --blue-port /dev/ttyUSB1 --bridge

# 8. Stress-test real YosysHQ/picorv32 RV32IM (MUL/DIV/REM) + 40% random mem_ready stalls
python3 tools/stress_picorv32_m.py
python3 -m shound --target picorv32 --ternary-slm --stall-pct 40 --steps 15

# 9. True HIL bridge: physical ESP32 (RED) -> live Icarus Verilog RTL
python3 tools/esp32_rtl_hil.py --sim --target toy --rounds 10
python3 tools/esp32_rtl_hil.py --red-port COM6 --target picorv32 --stall-pct 40

# 10. Retrain BitNet b1.58 from your real 3-hour hardware duel log & export model_data.h
python3 tools/retrain_from_duel.py --duel-log reports/nodemcu_duel_dataset.jsonl

# 11. Coverage-guided RV32IMC fuzzing (GNU as + QEMU golden oracle vs PicoRV32 IMC + 2-cycle ALU + stalls)
python3 -m shound --fuzz --ternary-slm --stall-pct 30 --steps 100 --reports-dir reports/fuzz
```

- See [firmware/nodemcu_duel/WIRING_AND_TEST.md](firmware/nodemcu_duel/WIRING_AND_TEST.md) for 3-wire UART crossover wiring and PlatformIO flashing.
- See [BUG_HUNTING_GUIDE.md](BUG_HUNTING_GUIDE.md) for where to hunt real bugs, how to verify & minimize them, and how to report them responsibly.
