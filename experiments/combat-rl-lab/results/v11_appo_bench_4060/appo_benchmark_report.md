# V11 Local RTX 4060 Head-to-Head Benchmark: Sync PPO vs Async 1-Step APPO + V-trace

- **Hardware**: `NVIDIA GeForce RTX 4060 Laptop GPU` (7.67 GB VRAM), `24` CPU threads, PyTorch `2.16.0+cu132`
- **Model**: `V11_MINI_CFG` (`15.26M` params, `d_model=224, 8R Top-2 MoE, C=32, T=128, N=48 (6x8), mb=6x4=24, sub_bs=12`)
- **Protocol**: Shared Stage 1A BC warmstart (`4 rounds x 32 eps`, `seed=42`, bit-identical weights + pre-seeded SIL) -> `30` updates (`8` Critic Warmup + `22` PPO), `klein4_sym=1, ping_pong=1, remix_prob=0.35`, `0 NaNs / 0 errors`.

## 1. Throughput, Overlap & GPU Utilization (Steady-State PPO `upd 10..30`)

| Metric | Arm 0: Sync PPO | Arm 1: Async APPO + V-trace | Delta / Ratio |
| :--- | :---: | :---: | :---: |
| **PPO Wall Time / upd** | `29.55 s` | **`26.37 s`** | **`1.120x` speedup** |
| **PPO Throughput (SPS)** | `208` | **`233`** | **`+12.1%`** |
| **Warmup Wall Time / upd (`2..8`)** | `14.80 s` | **`13.01 s`** | **`1.137x` speedup** |
| **Total 30-Upd Train Time** | `768.8 s` | **`690.5 s`** | **`1.113x` speedup** |
| Rollout `sim_s` (background in Async) | `8.20 s` | `15.76 s` | `100.0%` hidden |
| Learner `opt_s` (incl. `vtrace_s`) | `21.34 s` | `26.37 s` (vt=`2.45s`) | — |
| **Learner `overlap_wait_s`** | `8.20 s` (full sim) | **`0.00 s`** | **`-8.20 s/upd`** |
| Shadow Actor `_foreach_copy_` Sync | N/A | **`0.33 ms`** | `< 1 ms` |
| **GPU SM Util Mean (1 Hz, `upd 10..30`)** | `79.4%` | **`96.1%`** | **`+16.7 pp`** |
| **GPU SM Util P90** | `100.0%` | **`100.0%`** | **`+0.0 pp`** |
| PyTorch Peak VRAM (`< 4.8 GB` budget) | `4.01 GB` | `4.34 GB` | `+0.33 GB` |
| NaNs / Errors | `0` | `0` | Zero |

## 2. Learning Quality & Off-Policy V-trace Health (`upd 30` Full Eval)

| Metric | Pure BC (`upd 0`) | Arm 0: Sync PPO (`upd 30`) | Arm 1: Async APPO (`upd 30`) |
| :--- | :---: | :---: | :---: |
| **`V_priv EV` (last 5 upd mean)** | — | `+0.842` | `+0.834` |
| **`V_obs EV` (last 5 upd mean)** | — | `+0.523` | `+0.489` |
| **`beh_kl` (`mean(logp_beh - logp_cur)`)** | — | `0.0000` (on-policy) | `+0.00400` (Schulman: `0.00350`) |
| **`clip_rho_frac` (`mean(ratio_0 > 1.0)`)** | — | `0.0%` | `54.7%` |
| **SEEN16** (`win / 3* / ret`) | `37.5% / 18.8% / +0.24` | `43.8% / 37.5% / +4.55` | `62.5% / 37.5% / +7.50` |
| **U-V4(8)** (`win / 3* / ret`) | `0.0% / 0.0% / -7.11` | `12.5% / 12.5% / -2.78` | `12.5% / 12.5% / -1.99` |
| **U-NEW(8)** (`win / kr / ret`) | `0.0% / 21.8% / -7.64` | `25.0% / 37.2% / -1.84` | `25.0% / 44.3% / -2.67` |
| **TRY2-ABL(16)** (`T1 -> T2 real / T2 zero`) | — | `-2.31 -> +0.77 (31.2%) / -2.31` | `-2.33 -> -2.05 (18.8%) / -2.33` |
| **2x0-16** (`win / kr / ret`) | `0.0% / 27.1% / -6.99` | `18.8% / 40.8% / -2.33` | `6.2% / 34.6% / -4.94` |

## 3. Bonus CPU Worker & `mb_chunks` Scaling Check (`V11-Mini`, `N=48, T=128`)

| Config | Rollout / Epoch Time | Throughput / Peak VRAM |
| :--- | :---: | :---: |
| Workers `6x8` (`N=48`) | `7.747 s` | `793 sim-only SPS` |
| Workers `8x6` (`N=48`) | `7.710 s` | `797 sim-only SPS` |
| Workers `12x4` (`N=48`) | `7.464 s` | `823 sim-only SPS` |
| Learner `mb6xga4` (1 PPO epoch) | `6.072 s` | `2.94 GB peak VRAM` |
| Learner `mb12xga2` (1 PPO epoch) | `6.127 s` | `5.07 GB peak VRAM` |

## 4. Projected Colab L4 & A100 Speedup for `V11-85M` (`T=256`)

Measured RTX 4060 overhead factors: `vtrace_s / opt_sync = 11.5%`, `gpu_contention = 1.121x` (on 55W TDP laptop GPU), `sim_contention = 1.922x`.

| Target (`V11-85M`, `T=256`) | Sync PPO | Async APPO (Expected) | Async APPO (Conservative) | Warmup Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Colab L4 (24GB, 58 SM, 72W) — V11-85M** (`N=96`) | `126.9s` (`194` sps) | **`108.1s` (`227` sps, `1.17x`)** | `114.2s` (`1.11x`) | **`1.63x`** |
| **Colab A100 (80GB, 108 SM, 400W) — V11-85M** (`N=120`) | `63.0s` (`488` sps) | **`35.4s` (`868` sps, `1.78x`)** | `36.8s` (`1.71x`) | **`1.19x`** |
