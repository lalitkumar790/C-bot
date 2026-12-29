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

# Recommended mixed combo: ESP32 (RED, runs BitNet b1.58 SLM) + NodeMCU ESP8266 (BLUE)
pio run -e esp32_red    -t upload --upload-port /dev/ttyUSB0
pio run -e esp8266_blue -t upload --upload-port /dev/ttyUSB1

# Or two ESP32s:
pio run -e esp32_red  -t upload --upload-port /dev/ttyUSB0
pio run -e esp32_blue -t upload --upload-port /dev/ttyUSB1

# Or two ESP8266s:
pio run -e esp8266_red  -t upload --upload-port /dev/ttyUSB0
pio run -e esp8266_blue -t upload --upload-port /dev/ttyUSB1
```

*(On Windows, replace `/dev/ttyUSB0` and `/dev/ttyUSB1` with `COM3` and `COM4`, etc. Both ESP32 and ESP8266 share `LINK_BAUD=9600` so mixed wiring works directly!)*

---

## 3. Watch Them Duel & Collect Training Data

```bash
pip install pyserial

# Option A — Zero jumper wires (both plugged into laptop via USB, laptop relays packets):
python3 ../../tools/nodemcu_duel_host.py --red-port /dev/ttyUSB0 --blue-port /dev/ttyUSB1 --bridge

# Option B — With 3 UART crossover wires (ESP32 GPIO17<->D5, GPIO16<->D6, GND<->GND):
python3 ../../tools/nodemcu_duel_host.py --red-port /dev/ttyUSB0 --blue-port /dev/ttyUSB1
```

Press `Ctrl+C` anytime to see the live progress summary (rounds, bugs found/fixed, exact bug locations) and saved `reports/nodemcu_duel_dataset.jsonl`.

## 4. Test Without Hardware First

```bash
python3 tools/nodemcu_duel_host.py --sim --rounds 16
```
