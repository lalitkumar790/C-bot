# BitNet b1.58 (`SLMinferenceEngine`) Verification Planner Benchmark (v2)

Task upgraded from a 1-token label to a **4-field structured RV32I verification plan**:

```text
STRAT=<tactic> TARGET=<block> MODE=<DIRECTED|BOUNDARY|STRESS|FUZZ> RISK=<HIGH|MED|LOW>
```

Dataset splits (built with `tools/gen_verif_dataset.py`; vocab of `241` tokens built **strictly** from `train.txt`):
- **`train.txt`**: `4,032` rows
- **`val_gen.txt`**: `576` rows (**`32.2%` unseen `<UNK>` tokens**)
- **`val_oov.txt`**: `257` rows (**`49.0%` unseen `<UNK>` tokens** + noise + reordered words)

## Gradient Check (`nano_ternary_train --gradcheck`)
- **PASS** across all layers (`emb`, `norm_final`, `wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`, `norm_attn`, `norm_ffn`) with max relative error `0.00133`.

## Head-to-Head Results (Pure C11 `-O3 -mavx2`, zero PyTorch/NumPy)

| Model | Format | Size (KB) | Runtime SRAM | Train Exact-Match | **Val-GEN** (32.2% unseen) | **Val-OOV** (49.0% unseen) | `ms/cmd` | `tok/s` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32_d64_l2` (baseline) | FP32 (32 bpw) | `290.4` | `22.3 KB` | `3973/4032 (98.5%)` | `470/576 (81.6%)` | `173/257 (67.3%)` | `0.419` | `32,544` |
| `b3_d64_l2_e20` | Base-3 (1.6 bpw) | **`32.2`** (`9.0×` smaller) | `22.3 KB` | **`4032/4032 (100.0%)`** | `533/576 (92.5%)` | `169/257 (65.8%)` | **`0.395`** | **`34,548`** |
| `b3_d64_l2_e30` | Base-3 (1.6 bpw) | `37.1` | `22.9 KB` | `3869/4032 (96.0%)` | `389/576 (67.5%)` | `136/257 (52.9%)` | `0.556` | `24,517` |
| **`b3_d96_l2_e25` (WINNER)** | **Base-3 (1.6 bpw)** | **`65.7`** (`4.4×` smaller) | **`25.1 KB`** | `4018/4032 (99.7%)` | **`536/576 (93.1%)`** | **`188/257 (73.2%)`** | `1.063` | `12,831` |

### Key Finding
The **1.58-bit ternary BitNet (`b3_d96_l2_e25`)** acts as a strong regularizer and **beats the `4.4×` larger FP32 baseline on every single split**:
- **`+11.5%`** higher on unseen `Val-GEN` (`93.1%` vs `81.6%`)
- **`+5.9%`** higher on brutal 49%-OOV noise (`73.2%` vs `67.3%`)
- **`+1.2%`** higher on `Train` (`99.7%` vs `98.5%`)
- Promoted to `slm_engine/models/hound_planner_base3.tlm`.

*(The smaller `b3_d64_l2_e20` at `32.2 KB` is even faster than FP32 at `0.395 ms/cmd` / `34,548 tok/s` while still beating FP32 by `+10.9%` on `Val-GEN`.)*

## Live Hardware Verification With Winning Model
- **Red vs. Blue Duel (`--duel --ternary-slm --steps 12`)**: `24` coverage points · **`3` breaches found** · **`3` patches verified** · **`9` Blue holds** · **`0` open bugs**
- **Real `YosysHQ/picorv32` (`--target picorv32 --ternary-slm --steps 12`)**: `24` coverage points · **`12/12` campaigns PASSED** · **`0` false positives**
