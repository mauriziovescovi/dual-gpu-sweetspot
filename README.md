# Dual-GPU Asymmetric Power Limit & Acoustic-Thermal Sweet Spot

A zero-dependency Python (`stdlib` + `nvidia-smi`) benchmarking and telemetry tool to find the **acoustic-thermal sweet spot** of stacked multi-GPU LLM inference rigs using **asymmetric power limits**.

## Why Asymmetric Power Limits?

In dual-GPU air-cooled workstations (e.g., `2× RTX 3090` or `2× RTX 3060` in adjacent PCIe slots):
1. **Prefill** (long-context prompt processing) is compute-bound and scales with GPU power limit (`PL`), with diminishing returns at the top of the V/F curve (logarithmic saturation).
2. **Decode** (token generation) is memory-bandwidth-bound and remains largely invariant across moderate power-limit reductions.
3. **Thermal coupling (`ΔT`)** and **VBIOS fan curves** are non-linear: most cards sit on a flat acoustic floor (e.g., `69%` fan) until crossing a sharp **VBIOS acoustic knee** (`T_knee`, e.g., `66 °C` → `74%+` fan).

By capping the hotter/coupled GPU slightly lower and tuning the cooler/primary GPU just below `T_knee`, you can eliminate fan noise spikes and save ~100 W of peak power budget while keeping >96% of stock prefill speed.

---

## Baseline Study: Clara (`2× RTX 3090`, PCIe 4.0 ×16)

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
