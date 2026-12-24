# Dual-GPU Asymmetric Power Limit & Acoustic-Thermal Sweet Spot

A zero-dependency Python (`stdlib` + `nvidia-smi`) benchmarking and telemetry tool to find the **acoustic-thermal sweet spot** of stacked multi-GPU LLM inference rigs using **asymmetric power limits**.

## Why Asymmetric Power Limits?

In dual-GPU air-cooled workstations (e.g., `2× RTX 3090` or `2× RTX 3060` in adjacent PCIe slots):
1. **Prefill** (long-context prompt processing) is compute-bound and scales with GPU power limit (`PL`), with diminishing returns at the top of the V/F curve (logarithmic saturation).
2. **Decode** (token generation) is memory-bandwidth-bound and remains largely invariant across moderate power-limit reductions.
3. **Thermal coupling (`ΔT`)** and **VBIOS fan curves** are non-linear: most cards sit on a flat acoustic floor (e.g., `69%` fan) until crossing a sharp **VBIOS acoustic knee** (`T_knee`, e.g., `66 °C` → `74%+` fan).

By capping the hotter/coupled GPU slightly lower and tuning the cooler/primary GPU just below `T_knee`, you can eliminate fan noise spikes and save ~100 W of peak power budget while keeping >96% of stock prefill speed.

---

## Baseline Study: Clara (`2× RTX 3090`, PCIe 4.0 ×16, Antec C8)

Chassis & Airflow:
- **Case:** **Antec C8** adapted for the `ASRockRack ROME2D16-2T` (`EPYC 7402`) motherboard; **GPU 0** (bottom slot) draws fresh outside air directly through the bottom dust filter, while **GPU 1** (upper slot) sits above it with dual rear exhaust fans.

Tested on `SC117` (`41.4k–48.3k` prefill + `512` decode tokens, 1 Hz telemetry):

| Config (`GPU0/GPU1`) | Total Cap | Prefill (`tok/s`) | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `370W / 350W` (Stock) | 720 W | 7893–7912 | 252–300 | `66.1 °C / 74%` | `63.7 °C / 69%` | Crosses `66 °C` acoustic knee |
| `280W / 300W` | 580 W | 7131–7244 | 243–277 | `60.9 °C / 69%` | `66.5 °C / 72%` | GPU1 crosses knee |
| `300W / 300W` | 600 W | 7378–7419 | 257–275 | `60.9 °C / 69%` | `66.2 °C / 69%` | GPU1 on edge |
| **`320W / 300W` (Sweet Spot)** | **620 W** | **7582–7621 (`-3.8%`)** | **257–282** | **`58.8 °C / 69%`** | **`63.6 °C / 69%`** | **-100 W cap, locked on 69% acoustic floor** |

Predictive prefill curves on `GPU0` (`PL1 = 300 W`):
- **Linear (`280–320 W`):** `Prefill(PL0) ≈ 11.0 * PL0 + 4091 tok/s` (`< 0.12%` error)
- **Logarithmic (`280–370 W`):** `Prefill(PL0) ≈ 2607 * ln(PL0) - 7491 tok/s` (`< 0.7%` error)

---

## Replication Study: Maia (`2× RTX 3060`, Phanteks G500A)

Hardware:
- **GPU 0:** `NVIDIA GeForce RTX 3060` — **Gigabyte OC** (`0x407B1458`, VBIOS `94.06.25.00.C3`, triple-fan + rear positive-pressure fan feeding the inter-GPU tunnel, `PCIe Gen4 x16`, stock `170 W`, max `240 W`)
- **GPU 1:** `NVIDIA GeForce RTX 3060` — **NVIDIA Reference** (`0x250410DE`, VBIOS `94.06.2F.00.46`, `PCIe Gen4 x4`, stock `170 W`, max `180 W`, tight clearance above the Phanteks G500A PSU shroud)

### Long-Decode Verification (`42.3K` prefill + `2,048` decode tokens, `qwen4-35b-a3b-ud-iq4_xs`)

| Config (`GPU0/GPU1`) | Total Cap | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|---:|
| `170W / 170W` (Stock) | 340 W | 3514.3 | 100.0% | 91.8 | `64.0 °C / 88%` | `67.0 °C / 38%` |
| **`160W / 140W` (Asymmetric Sweet Spot)** | **300 W** | **3465.9** | **98.6%** | **93.8** | **`61.0 °C / 86%`** | **`62.0 °C / 0%` (Zero-RPM!)** |
| `170W / 140W` | 310 W | 3438.9 | 97.9% | 93.2 | `60.0 °C / 85%` | `67.0 °C / 42%` |
| `150W / 150W` (Symmetric 88% TDP) | 300 W | 3438.9 | 97.9% | 93.9 | `58.0 °C / 84%` | `66.0 °C / 37%` |
| `130W / 130W` (Symmetric 76% TDP) | 260 W | 3306.1 | 94.1% | 94.3 | `56.0 °C / 83%` | `64.0 °C / 34%` |

*(Note: At the exact same `300 W` total budget as `150W/150W`, shifting `10 W` from the choked bottom card to the free-breathing triple-fan `x16` card — **`160W/140W`** — delivers faster prefill (`3465.9` vs `3438.9 tok/s`, `98.6%` of stock), faster sustained decode than stock (`93.8` vs `91.8 tok/s`), and keeps GPU 1 in **Zero-RPM (`0%` fan, `62.0 °C`)** across the entire 2,048-token run.)*

### Fine-Grained Asymmetric Sweep (`42.3K` prefill + `512` decode tokens, 2 runs/point)

| Config (`GPU0/GPU1`) | `% TDP` | Total Cap | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | `ΔT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `170W / 170W` (Stock) | `100% / 100%` | 340 W | 3530.5 | 100.0% | 96.8 | `61.0 °C / 85%` | `68.0 °C / 40%` | `+7.0 °C` |
| `180W / 160W` | `106% / 94%` | 340 W | 3535.5 | 100.1% | 92.2 | `59.0 °C / 84%` | `67.0 °C / 39%` | `+8.0 °C` |
| `120W / 150W` | `71% / 88%` | 270 W | 3265.0 | 92.5% | 87.7 | `52.0 °C / 80%` | `65.0 °C / 34%` | `+13.0 °C` |
| `135W / 150W` | `79% / 88%` | 285 W | 3409.8 | 96.6% | 90.2 | `55.0 °C / 81%` | `66.0 °C / 38%` | `+11.0 °C` |
| **`150W / 150W` (Efficiency Sweet Spot)** | **`88% / 88%`** | **300 W** | **3474.9** | **98.4%** | **106.6** | **`55.0 °C / 82%`** | **`66.0 °C / 37%`** | **`+11.0 °C`** |
| `170W / 150W` | `100% / 88%` | 320 W | 3496.7 | 99.0% | 93.0 | `58.0 °C / 84%` | `66.0 °C / 35%` | `+8.0 °C` |
| `190W / 150W` | `112% / 88%` | 340 W | 3508.1 | 99.4% | 94.7 | `59.0 °C / 84%` | `66.0 °C / 37%` | `+7.0 °C` |

### Normalized Cross-Architecture Insights (`2× RTX 3090` vs `2× RTX 3060`)
1. **Universal `~86–88% TDP` Sweet Spot:**
   - On **Clara (`2× 3090`)**, `320W/300W` (`86.5% / 85.7% TDP`) retains **`96.2%`** of stock prefill while saving `100 W` and staying below the `66 °C` VBIOS acoustic knee.
   - On **Maia (`2× 3060`)**, `150W/150W` (`88.2% / 88.2% TDP`) retains **`98.4%`** of stock prefill while saving `40 W` and dropping GPU0 peak temp by `-6.0 °C` (`61 °C → 55 °C`). Pushing GPU0 beyond `100% TDP` (`180–190 W`) yields `< 0.5%` prefill gain.
2. **Normalized Logarithmic Law on Ampere (`GPU0`):**
   - Maia (`70.6%–111.8% TDP`): `Prefill(%) = 14.08 * ln(%TDP) + 34.02` (`R² = 0.813`, `max_err = 1.58%`).
3. **Thermal Coupling (`ΔT = T_GPU1 - T_GPU0`):**
   - Maia starts at `ΔT_idle = +5.0 °C` (`50 °C` vs `45 °C`) and reaches `ΔT_load = +7.0 °C` to `+13.0 °C` depending on GPU0 cap, while GPU1 stays on its quiet `31.5%–40%` fan curve (zero-RPM up to `50 °C`).

---

## Features (`gpu_power_sweep.py`)

- **Zero external dependencies:** Pure Python 3 `stdlib` + `nvidia-smi`.
- **Automatic power-limit restoration:** Restores original GPU power limits via `try/finally`, `atexit`, `SIGINT`, and `SIGTERM`.
- **1 Hz drift-corrected telemetry:** Logs `temperature.gpu`, `power.draw`, `utilization.gpu`, `fan.speed`, `clocks.sm`, and `clocks.mem` to CSV.
- **Cache-busted long prefill + decode:** Prepends a unique `Run-ID` per request so KV prefix caching never skews prefill measurements.
- **Automatic analysis:**
  - Detects each GPU's VBIOS **acoustic knee** (`T_knee`, acoustic floor `%`, zero-RPM ceiling).
  - Fits **linear** and **logarithmic** prefill curves (both raw `W → tok/s` and normalized `% TDP → % Stock Prefill`).
  - Quantifies inter-GPU thermal coupling (`ΔT_idle` and `ΔT_load`).
  - Recommends the **acoustic-thermal sweet spot**.

---

## Usage

### 1. Probe GPUs & LLM Endpoint
```bash
python3 gpu_power_sweep.py probe --url http://127.0.0.1:8088/v1
```

### 2. Run an Asymmetric Power Sweep
Using explicit Watts pairs:
```bash
python3 gpu_power_sweep.py sweep \
  --url http://127.0.0.1:8088/v1 \
  --pairs 370:350,320:300,300:300,280:300 \
  --prefill-chars 140000 \
  --max-tokens 512 \
  --runs-per-point 2 \
  --cooldown-temp 50 \
  --warmup \
  --tag clara_2x3090
```

Using **% of stock TDP** (portable across GPU tiers, e.g. `2× RTX 3060` 170 W):
```bash
python3 gpu_power_sweep.py sweep \
  --url http://127.0.0.1:8088/v1 \
  --pct0 75,85,95,100 \
  --pct1 85,95 \
  --runs-per-point 2 \
  --cooldown-seconds 15 \
  --tag maia_2x3060
```

### 3. Re-analyze Saved Results
```bash
python3 gpu_power_sweep.py analyze results/clara_2x3090_report.json \
  --telemetry-csv results/clara_2x3090_telemetry_1hz.csv
```

### 4. Run Unit Tests
```bash
python3 -m unittest -v tests/test_gpu_power_sweep.py
```

---

## License

[MIT](LICENSE)
