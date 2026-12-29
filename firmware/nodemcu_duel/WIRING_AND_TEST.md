# Dual NodeMCU Red vs. Blue Wiring & Testing Guide

Run **two NodeMCU boards** head-to-head:
- **Board 1 (`RED` — "The Breaker"):** Runs our **65.7 KB BitNet b1.58 ternary SLM** directly from Flash (`include/model_data.h`, ESP32) + online reward Q-table, sending attack packets to Blue.
- **Board 2 (`BLUE` — "The Protector"):** Checks each attack against its live RV32I fault mask, applies runtime patches & regressions, replies with verdicts + rewards, and spawns new random fault waves when cleared.

Both boards learn online from **each other's rewards** and stream `TRAIN_JSONL:` records over USB so you can retrain an even smarter BitNet b1.58 model on your PC!

---

## 1. Wiring (3 Jumper Wires — UART Crossover)

### Option A: Two **NodeMCU-32S (ESP32)** *(Recommended — runs the full BitNet b1.58 SLM!)*
| Board 1 (`RED`) | → | Board 2 (`BLUE`) |
| :--- | :---: | :--- |
| **`GPIO17` (`TX2`)** | → | **`GPIO16` (`RX2`)** |
| **`GPIO16` (`RX2`)** | → | **`GPIO17` (`TX2`)** |
| **`GND`** | → | **`GND`** |

### Option B: Two **NodeMCU v2/v3 (ESP8266)** *(Lightweight online-bandit mode)*
| Board 1 (`RED`) | → | Board 2 (`BLUE`) |
| :--- | :---: | :--- |
| **`D6` (`GPIO12`, TX)** | → | **`D5` (`GPIO14`, RX)** |
| **`D5` (`GPIO14`, RX)** | → | **`D6` (`GPIO12`, TX)** |
| **`GND`** | → | **`GND`** |

> **Important:** Always connect **`GND` to `GND`** between both boards. Do **not** connect `5V` between two USB-powered boards.

---

## 2. Flash Both Boards (PlatformIO)

```bash
cd firmware/nodemcu_duel

# For ESP32 (NodeMCU-32S)
pio run -e esp32_red  -t upload --upload-port /dev/ttyUSB0
pio run -e esp32_blue -t upload --upload-port /dev/ttyUSB1

# Or for ESP8266 (NodeMCU v2/v3)
pio run -e esp8266_red  -t upload --upload-port /dev/ttyUSB0
pio run -e esp8266_blue -t upload --upload-port /dev/ttyUSB1
```

*(On Windows, replace `/dev/ttyUSB0` and `/dev/ttyUSB1` with `COM3` and `COM4`, etc.)*

---

## 3. Watch Them Duel & Collect Training Data

```bash
pip install pyserial
python3 tools/nodemcu_duel_host.py --red-port /dev/ttyUSB0 --blue-port /dev/ttyUSB1
```

Both boards will continuously duel, print every attack/patch/Q-score update, and save `reports/nodemcu_duel_dataset.jsonl` for retraining your next `.tlm` model:

```bash
python3 tools/embed_tlm_header.py slm_engine/models/hound_planner_base3.tlm firmware/nodemcu_duel/include/model_data.h
```

## 4. Test Without Hardware First

```bash
python3 tools/nodemcu_duel_host.py --sim --rounds 16
```
