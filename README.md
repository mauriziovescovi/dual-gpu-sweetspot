# Dual-GPU Asymmetric Power Limit & Acoustic-Thermal Sweet Spot

**English** | [Italiano](README.it.md)

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B%20(stdlib%20only)-3776AB.svg)
![GPUs](https://img.shields.io/badge/Tested-RTX%203090%20%7C%20RTX%205070%20Ti%20%7C%20RTX%203060-76B900.svg)

<p align="center">
  <img src="assets/hero_dual_gpu.svg" alt="100% Stock TDP (Hot & Loud) vs 83-88% TDP Sweet Spot (Cool, Quiet & Full Speed)" width="100%">
</p>

A zero-dependency Python (`stdlib` + `nvidia-smi`) benchmarking and telemetry tool to find the **acoustic-thermal sweet spot** of stacked multi-GPU LLM inference rigs using **asymmetric power limits**.

> [!CAUTION]
> **Use at your own risk!** Modifying GPU power limits via `nvidia-smi`, pushing VBIOS limits, or running sustained thermal/compute sweeps puts real electrical and thermal stress on your hardware. **I am not responsible if you overheat, brick, melt, or blow up your GPUs, PSU, or computer** — everything is provided *"AS IS"* under the [MIT License](LICENSE) with zero warranty. Always monitor temperatures and stay within safe hardware limits.

## Why Asymmetric Power Limits?

In dual-GPU air-cooled workstations (e.g., `2× RTX 3090` or `2× RTX 3060` in adjacent PCIe slots):
1. **Prefill** (long-context prompt processing) is compute-bound and scales with GPU power limit (`PL`), with diminishing returns at the top of the V/F curve (logarithmic saturation).
2. **Decode** (token generation) is memory-bandwidth-bound and remains largely invariant across moderate power-limit reductions.
3. **Thermal coupling (`ΔT`)** and **VBIOS fan curves** are non-linear: most cards sit on a flat acoustic floor (e.g., `69%` fan) until crossing a sharp **VBIOS acoustic knee** (`T_knee`, e.g., `66 °C` → `74%+` fan).

By capping the hotter/coupled GPU slightly lower and tuning the cooler/primary GPU just below `T_knee`, you can eliminate fan noise spikes and save ~100 W of peak power budget while keeping >96% of stock prefill speed.

<p align="center">
  <img src="assets/rig_comparison.svg" alt="Sweet Spot Summary Across 3 Dual-GPU Rigs" width="100%">
</p>

---

## Rig A — Clara (`2× RTX 3090`, 48 GB VRAM, 720 W Stock TDP, Antec C8)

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

### Sustained Continuous Load (`20` consecutive runs, `44.7K` prefill + `512` decode, IPMI chassis fans capped at `75%`)

| Config (`GPU0/GPU1`) | Total Cap | Prefill (`tok/s`) | Decode (`tok/s`) | GPU0 Steady (`T / Fan`) | GPU1 Steady (`T / Fan`) | CPU / MB / NVMe (`°C`) |
|---|---:|---:|---:|---:|---:|---|
| `320W / 300W` (Short Sweet Spot) | 620 W | 7528.7 | 198.8 | `72.8 °C / 80.6%` | `72.7 °C / 78.0%` | `42.5` / `29–26` / `49.9–44.9` |
| `270W / 270W` | 540 W | 6911.4 | 193.4 | `69.2 °C / 76.6%` | `71.9 °C / 77.6%` | `43.0` / `30–27` / `50.9–48.9` |
| **`270W / 250W` (Sustained Cap)** | **520 W** | **6882.9** | **191.2** | **`69.2 °C / 76.8%`** | **`71.4 °C / 76.8%`** | **`43.5` / `30–28` / `50.9–50.9`** |
| `250W / 250W` | 500 W | 6411.5 | 195.2 | `67.2 °C / 74.8%` | `70.8 °C / 76.2%` | `43.1` / `30–27` / `50.9–49.9` |

*(Key finding: Under continuous sustained load with chassis fans capped at `75%`, **none** of the 4 profiles down to `250W/250W` stays below the `66 °C / 69%` VBIOS knee (`GPU 1` settles at `70.8–72.7 °C` even though CPU is `43 °C` and MB is `29–30 °C`). This proves the bottleneck is direct inter-GPU heat recirculation / GPU 0 backplate GDDR6X heating GPU 1 intake rather than ambient chassis air — requiring an airflow baffle/tunnel fan mod to stay below `66 °C` continuously.)*

---

## Rig B — Emma (`2× RTX 5070 Ti`, 32 GB VRAM, 600 W Stock TDP, Antec C8)

Hardware & Chassis:
- **Case:** **Antec C8** with **2× 140mm positive-pressure bottom intake fans at 1 cm** feeding GPU 1 directly.
- **GPU 0 (`01:00.0`):** `NVIDIA GeForce RTX 5070 Ti` — **PNY** (`0x143C196E`, VBIOS `98.03.58.00.23`, `PCIe Gen5 x8`, stock `300 W`, range `[250 W, 330 W]`).
- **GPU 1 (`03:00.0`):** `NVIDIA GeForce RTX 5070 Ti` — **PNY** (`0x143D196E`, VBIOS `98.03.58.00.24`, `PCIe Gen5 x8`, stock `300 W`, range `[250 W, 330 W]`) — `4–12 °C` cooler than GPU 0 thanks to the bottom 140mm intake.

### Dual-GPU Layer-Split (`--gpu 0,1 --gpu-mode split`, `96,850` prefill + `2,048` decode tokens)

| Config (`GPU0/GPU1`) | Total Cap | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | `ΔT` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `300W / 300W` (Stock) | 600 W | 19,911.0 | 100.0% | 253.1 | `56.0 °C / 0%` | `52.0 °C / 30%` | `-4.0 °C` |
| `250W / 300W` (Asymmetric) | 550 W | 19,631.9 | 98.6% | 259.1 | `58.0 °C / 30%` | `53.0 °C / 31%` | `-5.0 °C` |
| `275W / 275W` (Symmetric) | 550 W | 19,636.7 | 98.6% | 257.4 | `60.0 °C / 30%` | `54.0 °C / 31%` | `-6.0 °C` |
| **`250W / 250W` (83% TDP)** | **500 W** | **19,185.8** | **96.4%** | **275.5** | **`61.0 °C / 30%`** | **`52.0 °C / 31%`** | **`-9.0 °C`** |

*(Note: Both RTX 5070 Ti cards stay locked on their `30–31%` minimum fan floor across every configuration, with `250W/250W` saving `100 W` and delivering `96.4%` prefill + full decode.)*

### 3-Run Statistical Verification (`300W/300W` vs `250W/250W`, `96,850` prefill + `2,048` decode tokens)

| Config (`GPU0/GPU1`) | Total Cap | Prefill (`tok/s`, mean ± std) | `% Ref` | Decode (`tok/s`, mean ± std) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|---:|
| `300W / 300W` (Stock) | 600 W | 19,819.8 ± 130.9 | 100.0% | 250.9 ± 2.6 | `62.0 °C / 31%` | `54.0 °C / 30%` |
| **`250W / 250W` (83% TDP)** | **500 W** | **19,135.3 ± 43.2** | **96.5%** | **254.5 ± 4.4** | **`63.0 °C / 31%`** | **`51.0 °C / 30%`** |

*(Conclusion: With `n = 3` runs per point, capping both RTX 5070 Ti cards at `250 W` (`-100 W` total) retains `96.5%` of prefill throughput with zero decode degradation (`254.5 ± 4.4` vs `250.9 ± 2.6 tok/s`).)*

<details>
<summary><b>Expand Single-GPU Sweep (GPU 1 only, 96,851 prefill + 2,048 decode tokens)</b></summary>

| GPU 1 Power Cap (`% TDP`) | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU1 (`T / Fan`) | GPU0 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|
| `250 W` (`83.3%`) | 17,480.6 | 97.3% | 312.2 | `48.0 °C / 30%` | `31.0 °C / 0%` |
| **`275 W` (`91.7%`, Efficiency)** | **17,680.2** | **98.4%** | **300.8** | **`53.0 °C / 31%`** | **`31.0 °C / 0%`** |
| `300 W` (`100%`, Stock) | 17,972.1 | 100.0% | 345.4 | `56.0 °C / 31%` | `31.0 °C / 0%` |
| `330 W` (`110%`, Max VBIOS) | 17,918.4 | 99.7% | 314.7 | `57.0 °C / 31%` | `32.0 °C / 0%` |

*(Note: With the dual 140mm bottom intake fans at 1 cm, GPU 1 never exceeds `57.0 °C` and stays locked on its `30–31%` minimum fan floor even at `330 W`.)*

</details>

---

## Rig C — Maia (`2× RTX 3060`, 24 GB VRAM, 340 W Stock TDP, Phanteks G500A)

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

<details>
<summary><b>Expand Fine-Grained Asymmetric Sweep (42.3K prefill + 512 decode, 7 configs × 2 runs)</b></summary>

| Config (`GPU0/GPU1`) | `% TDP` | Total Cap | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | `ΔT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `170W / 170W` (Stock) | `100% / 100%` | 340 W | 3530.5 | 100.0% | 96.8 | `61.0 °C / 85%` | `68.0 °C / 40%` | `+7.0 °C` |
| `180W / 160W` | `106% / 94%` | 340 W | 3535.5 | 100.1% | 92.2 | `59.0 °C / 84%` | `67.0 °C / 39%` | `+8.0 °C` |
| `120W / 150W` | `71% / 88%` | 270 W | 3265.0 | 92.5% | 87.7 | `52.0 °C / 80%` | `65.0 °C / 34%` | `+13.0 °C` |
| `135W / 150W` | `79% / 88%` | 285 W | 3409.8 | 96.6% | 90.2 | `55.0 °C / 81%` | `66.0 °C / 38%` | `+11.0 °C` |
| **`150W / 150W` (Efficiency Sweet Spot)** | **`88% / 88%`** | **300 W** | **3474.9** | **98.4%** | **106.6** | **`55.0 °C / 82%`** | **`66.0 °C / 37%`** | **`+11.0 °C`** |
| `170W / 150W` | `100% / 88%` | 320 W | 3496.7 | 99.0% | 93.0 | `58.0 °C / 84%` | `66.0 °C / 35%` | `+8.0 °C` |
| `190W / 150W` | `112% / 88%` | 340 W | 3508.1 | 99.4% | 94.7 | `59.0 °C / 84%` | `66.0 °C / 37%` | `+7.0 °C` |

</details>

---

## Normalized Cross-Architecture Insights (`Rig A` vs `Rig B` vs `Rig C`)

<p align="center">
  <img src="assets/scaling_curves.svg" alt="Normalized Prefill Scaling vs Power Cap (% Stock TDP)" width="100%">
</p>

**Why the three curves have different slopes:**
- **RTX 3090 (`GA102`, steeper below 85% TDP):** `24 GB` of power-hungry **GDDR6X** (`384-bit`) draws a fixed `~75–90 W` floor that does not scale down when you lower the power limit, so cuts below `320 W` hit the SM/Tensor Core clocks harder (especially with `gpu-unlock` maximizing FP16/BF16 prefill throughput). Its `320W/300W` (`86.5% TDP`) sweet spot sits right before the steep drop-off while keeping both cards under the `66 °C` VBIOS acoustic knee.
- **RTX 5070 Ti (`GB203`, flattest efficiency curve):** Built on **TSMC 4N** with more efficient **GDDR7**, it retains `97.3%` prefill already at `250 W` (`83.3% TDP`, minimum VBIOS limit) and completely saturates by `300 W`.
- **RTX 3060 (`GA106`, high & flat above 80% TDP):** With a smaller `3,584`-core die and light **GDDR6** (`192-bit`, `~20–25 W`), `140–150 W` already saturates the V/F curve (`98.4–98.6%` prefill); additionally, `GPU 1` on a chipset `PCIe Gen4 x4` slot adds a fixed inter-GPU sync overhead that does not scale with GPU watts.
1. **Universal `~83–88% TDP` Sweet Spot:**
   - **Rig A — Clara (`2× 3090`):** `320W/300W` (`86.5% / 85.7% TDP`) retains **`96.2%`** of stock prefill while saving `100 W` and staying below the `66 °C` VBIOS acoustic knee.
   - **Rig B — Emma (`2× 5070 Ti`):** `250W/250W` (`83.3% TDP`) retains **`96.5%`** of stock prefill (`19,135` vs `19,820 tok/s`) with zero decode loss (`254.5 ± 4.4` vs `250.9 ± 2.6 tok/s`) and `-100 W` cap.
   - **Rig C — Maia (`2× 3060`):** `160W/140W` (`94.1% / 82.4% TDP`, `300 W` total) retains **`98.6%`** of stock prefill while saving `40 W`, improving decode (`93.8` vs `91.8 tok/s`), and keeping GPU 1 in **Zero-RPM (`0%`, `62 °C`)**.
2. **Normalized Logarithmic Law (`Prefill(%) = a · ln(%TDP) + b`):**
   - **Ampere (`Rig C — RTX 3060`, `71%–112% TDP`):** `Prefill(%) = 14.08 · ln(%TDP) + 34.02` (`R² = 0.813`, `max_err = 1.58%`).
   - **Blackwell (`Rig B — RTX 5070 Ti`, `83%–110% TDP`):** `Prefill(%) = 9.66 · ln(%TDP) + 54.77` (`R² = 0.826`, `max_err = 0.74%`).
3. **Thermal Coupling (`ΔT`):**
   - Chassis airflow dictates which card gets the higher cap: on Rig A (`Antec C8`, bottom intake), `GPU0` gets `+20 W` (`320W/300W`); on Rig B (`Antec C8`, 2×140mm on `GPU1`), `GPU1` runs `4–12 °C` cooler; on Rig C (`Phanteks G500A`, PSU shroud choking `GPU1`), `GPU0` gets `+20 W` (`160W/140W`).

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

## 3D-Printable Cooling Mods (`3d_mods/`)

For tight dual-GPU air-cooled builds (like dual Gigabyte RTX 3090s with a 2–3 mm gap), parametric **OpenSCAD** models (print in **PETG/ASA/ABS**, no supports) are included in `3d_mods/`:

- **[`3d_mods/gigabyte_3090_flat_tail_fan_bracket.scad`](3d_mods/gigabyte_3090_flat_tail_fan_bracket.scad)** — Minimalist `4mm` flat `120mm` fan bracket with integrated M3 anti-sag tabs (no duct, ~15 min print).
- **[`3d_mods/gigabyte_3090_antisag_fan_mount.scad`](3d_mods/gigabyte_3090_antisag_fan_mount.scad)** — Compact vertical `120mm` tail-fan mount + `24mm` focused micro-baffle (`Ø114mm → 110×45mm`) that anchors directly to the GPU **M3 anti-sag holes** via 2 flat-printed slotted L-brackets ([diagram](3d_mods/tail_fan_diagram.svg)).
- **[`3d_mods/gpu_120mm_duct.scad`](3d_mods/gpu_120mm_duct.scad)** — Parametric `120mm` side/front airflow duct (`85mm` lofted nozzle with internal straightening vane).

<p align="center">
  <img src="3d_mods/tail_fan_diagram.svg" alt="Side view of 120mm tail fan mounted on GPU anti-sag M3 holes" width="90%">
</p>

---

## Wanted: Community Rigs (`2× 5080`, `2× 5090`, `4090`, & Mixed Setups!)

This is an open, experimental hardware lab — **we want your weirdest and wildest multi-GPU setups!**
If you run **dual RTX 5080**, **dual RTX 5090**, **dual RTX 4090**, or **mixed-GPU Frankenrigs** (e.g. `5090 + 3090`, `4090 + 3060`, blower + open-air, tight PCIe slots):

1. Run a sweep with `gpu_power_sweep.py` (uses `stdlib` + `nvidia-smi`, restores your power limits on exit).
2. Open a **[Submit Rig Benchmark](../../issues/new?template=submit_rig_benchmark.md)** issue or a PR with your `results/<tag>_report.json` + `results/<tag>_telemetry_1hz.csv` and a quick note on your case & fan layout.

> **AI Agents Welcome:** Too lazy to run it manually? Point your favorite coding agent at this repo and let it run `probe`, execute a `sweep`, and open the Issue/PR with your results!

Every verified submission gets added to the cross-architecture table and normalized formula.

---

## License

[MIT](LICENSE)
