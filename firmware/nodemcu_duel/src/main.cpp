/*
 * silicon-hound: Dual NodeMCU Red vs. Blue Autonomous Microprocessor Duel
 *
 * Wiring (UART crossover between Board 1 [RED] and Board 2 [BLUE]):
 *   NodeMCU-32S (ESP32):
 *     RED GPIO17 (TX2) -> BLUE GPIO16 (RX2)
 *     RED GPIO16 (RX2) -> BLUE GPIO17 (TX2)
 *     RED GND          -> BLUE GND
 *
 *   NodeMCU v2/v3 (ESP8266):
 *     Use SoftwareSerial on D5 (RX=GPIO14) / D6 (TX=GPIO12), crossed + GND.
 *
 * Protocol (newline-delimited JSON over LinkSerial):
 *   RED  -> BLUE : {"role":"RED","round":1,"strat":"SLTU_CMP","mode":"BOUNDARY"}
 *   BLUE -> RED  : {"role":"BLUE","round":1,"strat":"SLTU_CMP","verdict":"BREACH_PATCHED","bugs_open":3,"reg_pass":1,"reward_red":5.5,"reward_blue":5.0}
 *
 * Both boards also print human-readable logs + `TRAIN_JSONL:{...}` lines to USB Serial (115200)
 * so `tools/nodemcu_duel_host.py` can visualize the duel and retrain BitNet b1.58 off-device.
 */

#include <Arduino.h>

#if defined(ESP32)
  HardwareSerial LinkSerial(2);
  #define LINK_RX 16
  #define LINK_TX 17
  #define LINK_BAUD 9600   // Matched to ESP8266 SoftwareSerial for mixed ESP32 <-> NodeMCU wiring
#elif defined(ESP8266)
  #include <SoftwareSerial.h>
  SoftwareSerial LinkSerial(14, 12); // RX=D5 (GPIO14), TX=D6 (GPIO12)
  #define LINK_BAUD 9600
#else
  #define LinkSerial Serial
  #define LINK_BAUD 115200
#endif

#if defined(USE_EMBEDDED_TLM) && defined(ROLE_RED)
extern "C" {
  #include "tlm_io.h"
}
#include "model_data.h"
static TlmPackage g_tlm;
static int g_tlm_ready = 0;
#endif

static const int NUM_STRATS = 8;
static const char* STRAT_NAMES[NUM_STRATS] = {
    "SMOKE_ALU",
    "SLTU_CMP",
    "LOAD_USE",
    "BRANCH_FLUSH",
    "SHIFTS",
    "STORE_LOAD",
    "X0_CHECK",
    "JAL_CTRL",
};

static const char* STRAT_PROMPTS[NUM_STRATS] = {
    "start campaign smoke alu test on rv32i",
    "missing sltu sign edge case on rv32i",
    "missing load use hazard on rv32i",
    "missing branch taken flush on rv32i",
    "missing srai arithmetic shift on rv32i",
    "missing sw lw roundtrip on rv32i",
    "check x0 immutability zero on rv32i",
    "missing jal link jump on rv32i",
};

#if defined(ROLE_BLUE)
static const char* STRAT_LOCATIONS[NUM_STRATS] = {
    "rv32i_cpu.v ALU ADD/SUB/XOR datapath",
    "rv32i_cpu.v SLTU/SLTIU comparator (signed instead of unsigned)",
    "rv32i_cpu.v rs1/rs2 load-to-use forwarding bypass mux",
    "rv32i_cpu.v IF/EX pipeline flush when ex_branch_taken=1",
    "rv32i_cpu.v SRA/SRAI ternary unsigned shift coercion",
    "rv32i_cpu.v DMEM word-aligned SW/LW port",
    "rv32i_cpu.v regfile x0 hardwired-zero write guard",
    "rv32i_cpu.v JAL/JALR link address & PC redirect",
};
#endif

static const uint8_t BUG_MASK_ALL = 0x0F; // bit0=SLTU, bit1=LOAD_USE, bit2=BRANCH_FLUSH, bit3=SRA

// Shared helper to extract JSON string/number values without external libs
static bool json_get_str(const String& s, const char* key, String& out) {
    String pat = String("\"") + key + "\":\"";
    int idx = s.indexOf(pat);
    if (idx < 0) return false;
    int start = idx + pat.length();
    int end = s.indexOf('"', start);
    if (end < 0) return false;
    out = s.substring(start, end);
    return true;
}

static bool json_get_float(const String& s, const char* key, float& out) {
    String pat = String("\"") + key + "\":";
    int idx = s.indexOf(pat);
    if (idx < 0) return false;
    int start = idx + pat.length();
    int end = start;
    while (end < (int)s.length() && (isDigit(s[end]) || s[end] == '-' || s[end] == '.')) end++;
    out = s.substring(start, end).toFloat();
    return true;
}

static int find_strat_idx(const String& name) {
    for (int i = 0; i < NUM_STRATS; i++) {
        if (name == STRAT_NAMES[i]) return i;
    }
    return 0;
}

#if defined(ROLE_BLUE)
static int popcount8(uint8_t x) {
    int c = 0;
    while (x) { c += (x & 1); x >>= 1; }
    return c;
}
#endif

// =====================================================================
// ROLE: RED ("The Breaker")
// =====================================================================
#if defined(ROLE_RED)

static float red_q[NUM_STRATS];
static uint32_t red_round = 0;
static uint32_t red_breaches = 0;
static bool waiting_reply = false;
static int last_strat = 0;
static unsigned long last_tx_ms = 0;

static int pick_red_strategy() {
    // epsilon-greedy using online rewards received from Blue
    int eps_roll = random(0, 100);
    int chosen = 0;
    if (eps_roll < 35) {
        chosen = random(0, NUM_STRATS);
    } else {
        float best = red_q[0];
        for (int i = 1; i < NUM_STRATS; i++) {
            if (red_q[i] > best) { best = red_q[i]; chosen = i; }
        }
    }

#if defined(USE_EMBEDDED_TLM)
    if (g_tlm_ready) {
        // Run the embedded 65.7 KB BitNet b1.58 model directly from Flash!
        size_t out_ids[24];
        size_t steps = 0;
        size_t out_n = tlm_generate_greedy(&g_tlm, STRAT_PROMPTS[chosen], out_ids, 24, &steps);
        char buf[160];
        tlm_format_tokens(&g_tlm, out_ids, out_n, buf, sizeof(buf));
        String pred_line(buf);
        int pos = pred_line.indexOf("STRAT=");
        if (pos >= 0) {
            int end = pred_line.indexOf(' ', pos);
            String strat_tok = (end >= 0) ? pred_line.substring(pos + 6, end) : pred_line.substring(pos + 6);
            chosen = find_strat_idx(strat_tok);
        }
    }
#endif
    return chosen;
}

static void send_attack() {
    red_round++;
    last_strat = pick_red_strategy();
    String pkt = String("{\"role\":\"RED\",\"round\":") + red_round +
                 ",\"strat\":\"" + STRAT_NAMES[last_strat] + "\"" +
                 ",\"prompt\":\"" + STRAT_PROMPTS[last_strat] + "\"" +
                 ",\"q\":" + String(red_q[last_strat], 2) + "}";
    LinkSerial.println(pkt);
    Serial.print("[RED TX] ");
    Serial.println(pkt);
    Serial.print("[RED] Round ");
    Serial.print(red_round);
    Serial.print(" | PROMPT: \"");
    Serial.print(STRAT_PROMPTS[last_strat]);
    Serial.print("\" | TRYING: ");
    Serial.println(STRAT_NAMES[last_strat]);
    waiting_reply = true;
    last_tx_ms = millis();
}

static void handle_blue_reply(const String& line) {
    String verdict;
    String location;
    float reward_red = 0.1f;
    float bugs_open = 0.0f;
    if (!json_get_str(line, "verdict", verdict)) return;
    json_get_str(line, "loc", location);
    json_get_float(line, "reward_red", reward_red);
    json_get_float(line, "bugs_open", bugs_open);

    // Online reinforcement update (Red learns from Blue's real verdict!)
    const float alpha = 0.35f;
    red_q[last_strat] += alpha * (reward_red - red_q[last_strat]);
    if (verdict == "BREACH_PATCHED" || verdict == "BREACH_OPEN") red_breaches++;

    Serial.print("[RED RX] verdict=");
    Serial.print(verdict);
    if (location.length() > 0) {
        Serial.print(" | WHERE: ");
        Serial.print(location);
    }
    Serial.print(" | reward_red=");
    Serial.print(reward_red, 2);
    Serial.print(" | updated_Q[");
    Serial.print(STRAT_NAMES[last_strat]);
    Serial.print("]=");
    Serial.print(red_q[last_strat], 2);
    Serial.print(" | total_breaches=");
    Serial.println(red_breaches);

    // Emit trainable JSONL row for off-device BitNet b1.58 retraining
    Serial.print("TRAIN_JSONL:{\"role\":\"red\",\"prompt\":\"");
    Serial.print(STRAT_PROMPTS[last_strat]);
    Serial.print("\",\"action\":\"STRAT=");
    Serial.print(STRAT_NAMES[last_strat]);
    Serial.print("\",\"reward\":");
    Serial.print(reward_red, 2);
    Serial.print(",\"verdict\":\"");
    Serial.print(verdict);
    Serial.println("\"}");

    waiting_reply = false;
}

void setup() {
    Serial.begin(115200);
#if defined(ESP32)
    LinkSerial.begin(LINK_BAUD, SERIAL_8N1, LINK_RX, LINK_TX);
#elif defined(ESP8266)
    LinkSerial.begin(LINK_BAUD);
#endif
    randomSeed(micros());
    for (int i = 0; i < NUM_STRATS; i++) red_q[i] = 1.0f;

#if defined(USE_EMBEDDED_TLM)
    if (tlm_load_buffer(&g_tlm, SHOUND_MODEL_DATA, SHOUND_MODEL_LEN, 1, 1, 0, 16384u) == 0) {
        g_tlm_ready = 1;
        Serial.println("[RED] Loaded embedded BitNet b1.58 SLM from Flash (zero-copy)!");
    } else {
        Serial.println("[RED] Embedded SLM load failed; falling back to online bandit planner.");
    }
#endif
    Serial.println("[RED] ESP32 Breaker ready (LINK_BAUD=9600). Waiting to duel BLUE...");
    delay(1500);
}

void loop() {
    String line;
    if (LinkSerial.available()) {
        line = LinkSerial.readStringUntil('\n');
    } else if (Serial.available()) {
        line = Serial.readStringUntil('\n');
    }
    line.trim();
    if (line.startsWith("{") && line.indexOf("\"role\":\"BLUE\"") >= 0) {
        handle_blue_reply(line);
        delay(800);
    }
    if (!waiting_reply) {
        send_attack();
    } else if (millis() - last_tx_ms > 5000) {
        Serial.println("[RED] Reply timeout; retrying link...");
        waiting_reply = false;
    }
}

#endif // ROLE_RED

// =====================================================================
// ROLE: BLUE ("The Protector")
// =====================================================================
#if defined(ROLE_BLUE)

static uint8_t active_bugs = BUG_MASK_ALL; // 4 live hardware bugs on embedded mini-DUT
static uint8_t reg_mask = 0;               // Accumulated regression tests from Red exploits
static float blue_q[NUM_STRATS];
static uint32_t blue_rounds = 0;
static uint32_t blue_saves = 0;
static uint32_t blue_holds = 0;

// Tiny on-chip differential check: Golden RV32I vs. active DUT bug mask
static bool run_dut_check(int strat_idx) {
    // Returns true if DUT breaches (mismatch vs. golden), false if clean pass
    if (strat_idx == 1 && (active_bugs & 0x01)) return true; // SLTU signedness bug
    if (strat_idx == 2 && (active_bugs & 0x02)) return true; // Load-use forwarding hazard
    if (strat_idx == 3 && (active_bugs & 0x04)) return true; // Branch flush shadow leak
    if (strat_idx == 4 && (active_bugs & 0x08)) return true; // SRA ternary unsigned coercion
    return false;
}

static bool apply_blue_patch(int strat_idx) {
    if (strat_idx == 1 && (active_bugs & 0x01)) { active_bugs &= ~0x01; reg_mask |= 0x01; return true; }
    if (strat_idx == 2 && (active_bugs & 0x02)) { active_bugs &= ~0x02; reg_mask |= 0x02; return true; }
    if (strat_idx == 3 && (active_bugs & 0x04)) { active_bugs &= ~0x04; reg_mask |= 0x04; return true; }
    if (strat_idx == 4 && (active_bugs & 0x08)) { active_bugs &= ~0x08; reg_mask |= 0x08; return true; }
    return false;
}

static void handle_red_attack(const String& line) {
    String strat;
    float round_f = 0;
    if (!json_get_str(line, "strat", strat)) return;
    json_get_float(line, "round", round_f);
    int idx = find_strat_idx(strat);
    blue_rounds++;

    bool breached = run_dut_check(idx);
    String verdict = "HELD";
    float reward_red = 0.2f;
    float reward_blue = 1.0f;

    if (breached) {
        bool patched = apply_blue_patch(idx);
        bool verified = patched && !run_dut_check(idx);
        if (verified) {
            verdict = "BREACH_PATCHED";
            reward_red = 5.5f;
            reward_blue = 5.0f;
            blue_saves++;
        } else {
            verdict = "BREACH_OPEN";
            reward_red = 6.0f;
            reward_blue = -1.0f;
        }
    } else {
        blue_holds++;
    }

    // Online Blue reinforcement update
    blue_q[idx] += 0.35f * (reward_blue - blue_q[idx]);

    int open_cnt = popcount8(active_bugs);
    int reg_cnt = popcount8(reg_mask);

    String reply = String("{\"role\":\"BLUE\",\"round\":") + (uint32_t)round_f +
                   ",\"strat\":\"" + strat + "\"" +
                   ",\"verdict\":\"" + verdict + "\"" +
                   ",\"loc\":\"" + STRAT_LOCATIONS[idx] + "\"" +
                   ",\"bugs_open\":" + open_cnt +
                   ",\"reg_pass\":" + reg_cnt +
                   ",\"reward_red\":" + String(reward_red, 2) +
                   ",\"reward_blue\":" + String(reward_blue, 2) + "}";
    LinkSerial.println(reply);
    Serial.print("[BLUE RX] ");
    Serial.println(line);
    Serial.print("[BLUE] Verdict=");
    Serial.print(verdict);
    Serial.print(" | WHERE: ");
    Serial.print(STRAT_LOCATIONS[idx]);
    Serial.print(" | Open=");
    Serial.print(open_cnt);
    Serial.print(" Reg=");
    Serial.println(reg_cnt);
    Serial.print("[BLUE TX] ");
    Serial.println(reply);

    Serial.print("TRAIN_JSONL:{\"role\":\"blue\",\"strat\":\"");
    Serial.print(strat);
    Serial.print("\",\"verdict\":\"");
    Serial.print(verdict);
    Serial.print("\",\"loc\":\"");
    Serial.print(STRAT_LOCATIONS[idx]);
    Serial.print("\",\"reward\":");
    Serial.print(reward_blue, 2);
    Serial.print(",\"bugs_open\":");
    Serial.print(open_cnt);
    Serial.println("}");

    // Endless co-evolution: after clearing all bugs for a wave, start a fresh random bug wave!
    if (open_cnt == 0 && (blue_rounds % 12 == 0)) {
        active_bugs = (uint8_t)(random(1, 16));
        reg_mask = 0;
        Serial.print("[BLUE] Wave cleared! Injecting new randomized fault wave mask=0x");
        Serial.println(active_bugs, HEX);
    }
}

void setup() {
    Serial.begin(115200);
#if defined(ESP32)
    LinkSerial.begin(LINK_BAUD, SERIAL_8N1, LINK_RX, LINK_TX);
#elif defined(ESP8266)
    LinkSerial.begin(LINK_BAUD);
#endif
    randomSeed(micros() ^ 0xA5A5);
    for (int i = 0; i < NUM_STRATS; i++) blue_q[i] = 1.0f;
    Serial.println("[BLUE] NodeMCU Protector ready (LINK_BAUD=9600) with 4 live RV32I fault sites. Listening for RED...");
}

void loop() {
    String line;
    if (LinkSerial.available()) {
        line = LinkSerial.readStringUntil('\n');
    } else if (Serial.available()) {
        line = Serial.readStringUntil('\n');
    }
    line.trim();
    if (line.startsWith("{") && line.indexOf("\"role\":\"RED\"") >= 0) {
        handle_red_attack(line);
    }
}

#endif // ROLE_BLUE
