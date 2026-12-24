---
name: Submit Rig Benchmark
about: Share your dual-GPU / multi-GPU (or mixed GPU!) power sweep results to expand the study
title: "[RIG] <GPU0 + GPU1> (<Case>)"
labels: benchmark-submission
---

### Hardware & Airflow
- **GPUs:** (e.g. `2x RTX 5090`, `RTX 4090 + RTX 3090`, `2x RTX 5080`)
- **Case & Cooling:** (e.g. airflow, slot spacing, bottom intake, blower vs open-air)
- **Inference Engine & Model:** (e.g. `llama.cpp`, `Strata`, `vLLM`, `Basalt`, quantization)

### Sweep Output
Paste the `Analysis Report` table printed by `gpu_power_sweep.py` and attach (or link) your:
- `results/<tag>_report.json`
- `results/<tag>_telemetry_1hz.csv`

```text
Paste summary output here
```
