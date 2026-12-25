# Dual-GPU Asymmetric Power Limit & Sweet Spot Acustico-Termico

[English](README.md) | **Italiano**

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B%20(solo%20stdlib)-3776AB.svg)
![GPUs](https://img.shields.io/badge/Testato%20su-RTX%203090%20%7C%20RTX%205070%20Ti%20%7C%20RTX%203060-76B900.svg)

<p align="center">
  <img src="assets/hero_dual_gpu.svg" alt="100% Stock TDP (Caldo e Rumoroso) vs 83-88% TDP Sweet Spot (Fresco, Silenzioso e Veloce)" width="100%">
</p>

Strumento Python senza dipendenze esterne (`stdlib` + `nvidia-smi`) per misurare e trovare lo **sweet spot acustico-termico** di workstation multi-GPU per inferenza LLM tramite **power limit asimmetrici**.

> [!CAUTION]
> **Usa questo strumento a tuo rischio e pericolo!** Modificare i power limit delle GPU tramite `nvidia-smi`, spingere i limiti VBIOS o eseguire sweep termici prolungati sottopone l'hardware a stress elettrico e termico reale. **Non mi assumo alcuna responsabilità se surriscaldi, fondi o fai saltare in aria le tue GPU, l'alimentatore o il tuo computer** — tutto è fornito *"AS IS"* sotto [Licenza MIT](LICENSE) senza alcuna garanzia. Controlla sempre le temperature e resta entro i limiti sicuri del tuo hardware.

## Perché i Power Limit Asimmetrici?

Nelle workstation dual-GPU raffreddate ad aria (es. `2× RTX 3090`, `2× RTX 5070 Ti` o `2× RTX 3060` in slot PCIe adiacenti):
1. **Prefill** (elaborazione di prompt lunghi) è *compute-bound* e scala col power limit (`PL`), con rendimenti decrescenti nella parte alta della curva V/F (saturazione logaritmica).
2. **Decode** (generazione dei token) è *memory-bandwidth-bound* e resta pressoché invariante anche riducendo il power limit del 12–17%.
3. **Accoppiamento termico (`ΔT`)** e **curve ventole VBIOS** sono non lineari: molte schede restano su un pavimento acustico piatto (es. `69%` ventola) fino a quando superano un **ginocchio acustico VBIOS** (`T_knee`, es. `66 °C` → `74%+` ventola).

Limitando leggermente di più la GPU termicamente svantaggiata e regolando la GPU principale appena sotto `T_knee`, si eliminano gli sbalzi di rumore e si risparmiano `40–100 W` di picco mantenendo il `96–99%` della velocità di prefill stock e il `100%` del decode.

<p align="center">
  <img src="assets/rig_comparison.svg" alt="Riepilogo Sweet Spot sui 3 Rig Dual-GPU" width="100%">
</p>

---

## Rig A — Clara (`2× RTX 3090`, 48 GB VRAM, 720 W TDP Stock, Antec C8)

Case e flussi d'aria:
- **Case:** **Antec C8** adattato alla scheda madre `ASRockRack ROME2D16-2T` (`EPYC 7402`); **GPU 0** (slot inferiore) pesca aria fresca direttamente dal fondo dall'esterno attraverso il solo filtro antipolvere, mentre **GPU 1** (slot superiore) riceve l'aria riscaldata con doppia ventola posteriore in estrazione.

Testato su `SC117` (`41.4k–48.3k` prefill + `512` token di decode, telemetria a 1 Hz):

| Config (`GPU0/GPU1`) | Cap Totale | Prefill (`tok/s`) | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | Note |
|---|---:|---:|---:|---:|---:|---|
| `370W / 350W` (Stock) | 720 W | 7893–7912 | 252–300 | `66.1 °C / 74%` | `63.7 °C / 69%` | Supera il ginocchio dei `66 °C` |
| `280W / 300W` | 580 W | 7131–7244 | 243–277 | `60.9 °C / 69%` | `66.5 °C / 72%` | GPU1 supera il ginocchio |
| `300W / 300W` | 600 W | 7378–7419 | 257–275 | `60.9 °C / 69%` | `66.2 °C / 69%` | GPU1 al limite |
| **`320W / 300W` (Sweet Spot)** | **620 W** | **7582–7621 (`-3.8%`)** | **257–282** | **`58.8 °C / 69%`** | **`63.6 °C / 69%`** | **`-100 W` di cap, bloccate al pavimento acustico `69%`** |

Formule predittive del prefill su `GPU0` (`PL1 = 300 W`):
- **Lineare (`280–320 W`):** `Prefill(PL0) ≈ 11.0 * PL0 + 4091 tok/s` (errore `< 0.12%`)
- **Logaritmica (`280–370 W`):** `Prefill(PL0) ≈ 2607 * ln(PL0) - 7491 tok/s` (errore `< 0.7%`)

### Stress-Test Continuo a Regime (`20` run consecutivi, `44.7K` prefill + `512` decode, ventole case IPMI cappate al `75%`)

| Config (`GPU0/GPU1`) | Cap Totale | Prefill (`tok/s`) | Decode (`tok/s`) | GPU0 Regime (`T / Fan`) | GPU1 Regime (`T / Fan`) | CPU / MB / NVMe (`°C`) |
|---|---:|---:|---:|---:|---:|---|
| `320W / 300W` (Sweet Spot Breve) | 620 W | 7528.7 | 198.8 | `72.8 °C / 80.6%` | `72.7 °C / 78.0%` | `42.5` / `29–26` / `49.9–44.9` |
| `270W / 270W` | 540 W | 6911.4 | 193.4 | `69.2 °C / 76.6%` | `71.9 °C / 77.6%` | `43.0` / `30–27` / `50.9–48.9` |
| **`270W / 250W` (Cap Continuo)** | **520 W** | **6882.9** | **191.2** | **`69.2 °C / 76.8%`** | **`71.4 °C / 76.8%`** | **`43.5` / `30–28` / `50.9–50.9`** |
| `250W / 250W` | 500 W | 6411.5 | 195.2 | `67.2 °C / 74.8%` | `70.8 °C / 76.2%` | `43.1` / `30–27` / `50.9–49.9` |

*(Risultato chiave: in carico continuo prolungato con ventole case cappate al `75%`, **nessuno** dei 4 profili fino a `250W/250W` mantiene entrambe le 3090 sotto la soglia VBIOS dei `66 °C / 69%` (`GPU 1` si stabilizza a `70.8–72.7 °C` pur con CPU a `43 °C` e MB a `29–30 °C`). Questo dimostra che il collo di bottiglia è il ricircolo diretto / backplate GDDR6X tra GPU 0 e GPU 1, non l'aria ambiente del case.)*

---

## Rig B — Emma (`2× RTX 5070 Ti`, 32 GB VRAM, 600 W TDP Stock, Antec C8)

Hardware e flussi d'aria:
- **Case:** **Antec C8** con **2 ventole positive da 140mm sul fondo a 1 cm di distanza** che soffiano direttamente su GPU 1.
- **GPU 0 (`01:00.0`):** `NVIDIA GeForce RTX 5070 Ti` — **PNY** (`0x143C196E`, VBIOS `98.03.58.00.23`, `PCIe Gen5 x8`, stock `300 W`, range `[250 W, 330 W]`).
- **GPU 1 (`03:00.0`):** `NVIDIA GeForce RTX 5070 Ti` — **PNY** (`0x143D196E`, VBIOS `98.03.58.00.24`, `PCIe Gen5 x8`, stock `300 W`, range `[250 W, 330 W]`) — `4–12 °C` più fresca di GPU 0 grazie alle due 140mm dal fondo.

### Dual-GPU Layer-Split (`--gpu 0,1 --gpu-mode split`, `96,850` prefill + `2,048` decode)

| Config (`GPU0/GPU1`) | Cap Totale | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | `ΔT` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `300W / 300W` (Stock) | 600 W | 19,911.0 | 100.0% | 253.1 | `56.0 °C / 0%` | `52.0 °C / 30%` | `-4.0 °C` |
| `250W / 300W` (Asimmetrico) | 550 W | 19,631.9 | 98.6% | 259.1 | `58.0 °C / 30%` | `53.0 °C / 31%` | `-5.0 °C` |
| `275W / 275W` (Simmetrico) | 550 W | 19,636.7 | 98.6% | 257.4 | `60.0 °C / 30%` | `54.0 °C / 31%` | `-6.0 °C` |
| **`250W / 250W` (83% TDP)** | **500 W** | **19,185.8** | **96.4%** | **275.5** | **`61.0 °C / 30%`** | **`52.0 °C / 31%`** | **`-9.0 °C`** |

*(Nota: entrambe le RTX 5070 Ti restano bloccate sul pavimento minimo VBIOS del `30–31%` in ogni configurazione; a `250W/250W` si risparmiano `100 W` mantenendo il `96.4%` del prefill e decode pieno.)*

### Verifica Statistica su 3 Run (`300W/300W` vs `250W/250W`, `96,850` prefill + `2,048` decode)

| Config (`GPU0/GPU1`) | Cap Totale | Prefill (`tok/s`, media ± std) | `% Ref` | Decode (`tok/s`, media ± std) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|---:|
| `300W / 300W` (Stock) | 600 W | 19,819.8 ± 130.9 | 100.0% | 250.9 ± 2.6 | `62.0 °C / 31%` | `54.0 °C / 30%` |
| **`250W / 250W` (83% TDP)** | **500 W** | **19,135.3 ± 43.2** | **96.5%** | **254.5 ± 4.4** | **`63.0 °C / 31%`** | **`51.0 °C / 30%`** |

*(Conclusione: su `n = 3` run per punto, limitare entrambe le RTX 5070 Ti a `250 W` (`-100 W` totali) conserva il `96.5%` del prefill senza alcuna perdita in decode: `254.5 ± 4.4` vs `250.9 ± 2.6 tok/s`.)*

<details>
<summary><b>Espandi Sweep Single-GPU (solo GPU 1, 96,851 prefill + 2,048 decode)</b></summary>

| Power Cap GPU 1 (`% TDP`) | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU1 (`T / Fan`) | GPU0 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|
| `250 W` (`83.3%`) | 17,480.6 | 97.3% | 312.2 | `48.0 °C / 30%` | `31.0 °C / 0%` |
| **`275 W` (`91.7%`, Efficienza)** | **17,680.2** | **98.4%** | **300.8** | **`53.0 °C / 31%`** | **`31.0 °C / 0%`** |
| `300 W` (`100%`, Stock) | 17,972.1 | 100.0% | 345.4 | `56.0 °C / 31%` | `31.0 °C / 0%` |
| `330 W` (`110%`, Max VBIOS) | 17,918.4 | 99.7% | 314.7 | `57.0 °C / 31%` | `32.0 °C / 0%` |

</details>

---

## Rig C — Maia (`2× RTX 3060`, 24 GB VRAM, 340 W TDP Stock, Phanteks G500A)

Hardware e flussi d'aria:
- **GPU 0:** `NVIDIA GeForce RTX 3060` — **Gigabyte OC** (`0x407B1458`, VBIOS `94.06.25.00.C3`, triventola + ventola positiva in coda che raffredda il tunnel inter-GPU, `PCIe Gen4 x16`, stock `170 W`, max `240 W`).
- **GPU 1:** `NVIDIA GeForce RTX 3060` — **NVIDIA Reference** (`0x250410DE`, VBIOS `94.06.2F.00.46`, `PCIe Gen4 x4`, stock `170 W`, max `180 W`, pochissimo spazio sopra il copri-alimentatore del Phanteks G500A).

### Verifica Decode Lungo (`42.3K` prefill + `2,048` decode, `qwen4-35b-a3b-ud-iq4_xs`)

| Config (`GPU0/GPU1`) | Cap Totale | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) |
|---|---:|---:|---:|---:|---:|---:|
| `170W / 170W` (Stock) | 340 W | 3514.3 | 100.0% | 91.8 | `64.0 °C / 88%` | `67.0 °C / 38%` |
| **`160W / 140W` (Sweet Spot Asimmetrico)** | **300 W** | **3465.9** | **98.6%** | **93.8** | **`61.0 °C / 86%`** | **`62.0 °C / 0%` (Zero-RPM!)** |
| `170W / 140W` | 310 W | 3438.9 | 97.9% | 93.2 | `60.0 °C / 85%` | `67.0 °C / 42%` |
| `150W / 150W` (Simmetrico 88% TDP) | 300 W | 3438.9 | 97.9% | 93.9 | `58.0 °C / 84%` | `66.0 °C / 37%` |
| `130W / 130W` (Simmetrico 76% TDP) | 260 W | 3306.1 | 94.1% | 94.3 | `56.0 °C / 83%` | `64.0 °C / 34%` |

*(Nota: a parità esatta di `300 W` totali con `150W/150W`, spostare `10 W` dalla scheda inferiore soffocata a quella superiore triventola `x16` — **`160W/140W`** — migliora il prefill (`3465.9` vs `3438.9 tok/s`, `98.6%` dello stock), mantiene il decode sopra lo stock (`93.8` vs `91.8 tok/s`) e lascia GPU 1 in **Zero-RPM (`0%` ventola, `62.0 °C`)** per tutti i 2.048 token.)*

<details>
<summary><b>Espandi Sweep Asimmetrico Dettagliato (42.3K prefill + 512 decode, 7 config × 2 run)</b></summary>

| Config (`GPU0/GPU1`) | `% TDP` | Cap Totale | Prefill (`tok/s`) | `% Ref` | Decode (`tok/s`) | GPU0 (`T / Fan`) | GPU1 (`T / Fan`) | `ΔT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `170W / 170W` (Stock) | `100% / 100%` | 340 W | 3530.5 | 100.0% | 96.8 | `61.0 °C / 85%` | `68.0 °C / 40%` | `+7.0 °C` |
| `180W / 160W` | `106% / 94%` | 340 W | 3535.5 | 100.1% | 92.2 | `59.0 °C / 84%` | `67.0 °C / 39%` | `+8.0 °C` |
| `120W / 150W` | `71% / 88%` | 270 W | 3265.0 | 92.5% | 87.7 | `52.0 °C / 80%` | `65.0 °C / 34%` | `+13.0 °C` |
| `135W / 150W` | `79% / 88%` | 285 W | 3409.8 | 96.6% | 90.2 | `55.0 °C / 81%` | `66.0 °C / 38%` | `+11.0 °C` |
| **`150W / 150W` (Efficienza)** | **`88% / 88%`** | **300 W** | **3474.9** | **98.4%** | **106.6** | **`55.0 °C / 82%`** | **`66.0 °C / 37%`** | **`+11.0 °C`** |
| `170W / 150W` | `100% / 88%` | 320 W | 3496.7 | 99.0% | 93.0 | `58.0 °C / 84%` | `66.0 °C / 35%` | `+8.0 °C` |
| `190W / 150W` | `112% / 88%` | 340 W | 3508.1 | 99.4% | 94.7 | `59.0 °C / 84%` | `66.0 °C / 37%` | `+7.0 °C` |

</details>

---

## Analisi Comparativa Normalizzata (`Rig A` vs `Rig B` vs `Rig C`)

<p align="center">
  <img src="assets/scaling_curves.svg" alt="Normalized Prefill Scaling vs Power Cap (% Stock TDP)" width="100%">
</p>

**Perché le tre curve hanno pendenze diverse:**
- **RTX 3090 (`GA102`, più ripida sotto l'85% TDP):** i `24 GB` di **GDDR6X** (`384-bit`) assorbono una quota fissa di `~75–90 W` che non scende tagliando il power limit; quindi i tagli sotto `320 W` riducono di più i clock SM/Tensor Core (specie con `gpu-unlock` attivo). Il suo sweet spot a `320W/300W` (`86.5% TDP`) si ferma esattamente prima della discesa ripida, restando sotto il ginocchio VBIOS dei `66 °C`.
- **RTX 5070 Ti (`GB203`, curva più efficiente):** costruita su **TSMC 4N** con **GDDR7** efficiente, mantiene il `97.3%` del prefill già a `250 W` (`83.3% TDP`, minimo VBIOS) e satura completamente entro `300 W`.
- **RTX 3060 (`GA106`, alta e piatta sopra l'80% TDP):** con un die più piccolo (`3.584` core) e **GDDR6** leggera (`192-bit`, `~20–25 W`), già a `140–150 W` satura la curva V/F (`98.4–98.6%` prefill); inoltre `GPU 1` su slot chipset `PCIe Gen4 x4` introduce una quota fissa di sincronizzazione inter-GPU che non scala coi Watt.

1. **Sweet Spot universale attorno all'`83–88% TDP`:**
   - **Rig A — Clara (`2× 3090`):** `320W/300W` (`86.5% / 85.7% TDP`) conserva il **`96.2%`** del prefill, risparmia `100 W` e resta sotto il ginocchio acustico (`66 °C`).
   - **Rig B — Emma (`2× 5070 Ti`):** `250W/250W` (`83.3% TDP`) conserva il **`96.5%`** del prefill (`19,135` vs `19,820 tok/s`) con zero perdita in decode (`254.5 ± 4.4` vs `250.9 ± 2.6 tok/s`) e `-100 W`.
   - **Rig C — Maia (`2× 3060`):** `160W/140W` (`94.1% / 82.4% TDP`, `300 W` totali) conserva il **`98.6%`** del prefill, risparmia `40 W`, migliora il decode (`93.8` vs `91.8 tok/s`) e tiene GPU 1 in **Zero-RPM (`0%`, `62 °C`)**.
2. **Legge Logaritmica Normalizzata (`Prefill(%) = a · ln(%TDP) + b`):**
   - **Ampere (`Rig C — RTX 3060`, `71%–112% TDP`):** `Prefill(%) = 14.08 · ln(%TDP) + 34.02` (`R² = 0.813`, `max_err = 1.58%`).
   - **Blackwell (`Rig B — RTX 5070 Ti`, `83%–110% TDP`):** `Prefill(%) = 9.66 · ln(%TDP) + 54.77` (`R² = 0.826`, `max_err = 0.74%`).
3. **Accoppiamento Termico (`ΔT`):**
   - I flussi d'aria del case determinano a quale GPU dare più margine: su Rig A (`Antec C8`, presa dal fondo) `GPU0` riceve `+20 W` (`320W/300W`); su Rig B (`Antec C8`, 2×140mm su `GPU1`) `GPU1` resta `4–12 °C` più fresca; su Rig C (`Phanteks G500A`, PSU shroud che soffoca `GPU1`) `GPU0` riceve `+20 W` (`160W/140W`).

---

## Funzionalità (`gpu_power_sweep.py`)

- **Zero dipendenze esterne:** solo Python 3 `stdlib` + `nvidia-smi`.
- **Ripristino automatico dei power limit:** ripristina i limiti originali tramite `try/finally`, `atexit`, `SIGINT` e `SIGTERM`.
- **Telemetria a 1 Hz drift-corrected:** registra `temperature.gpu`, `power.draw`, `utilization.gpu`, `fan.speed`, `clocks.sm` e `clocks.mem` in CSV.
- **Prefill lungo + decode anti-cache:** antepone un `Run-ID` univoco a ogni richiesta per evitare che la KV prefix cache falsi la misura di prefill.
- **Analisi automatica:** rilevamento del ginocchio acustico VBIOS (`T_knee`), fit lineare e logaritmico (in Watt e `% TDP`), calcolo di `ΔT` e raccomandazione dello sweet spot.

---

## Utilizzo

```bash
# 1. Verifica GPU e endpoint LLM
python3 gpu_power_sweep.py probe --url http://127.0.0.1:8088/v1

# 2. Sweep asimmetrico con coppie esplicite
python3 gpu_power_sweep.py sweep \
  --url http://127.0.0.1:8088/v1 \
  --pairs 370:350,320:300,300:300,280:300 \
  --prefill-chars 140000 \
  --max-tokens 2048 \
  --runs-per-point 2 \
  --cooldown-temp 50 \
  --tag my_rig

# 3. Riesegui l'analisi su dati salvati
python3 gpu_power_sweep.py analyze results/my_rig_report.json \
  --telemetry-csv results/my_rig_telemetry_1hz.csv

# 4. Unit test
python3 -m unittest -v tests/test_gpu_power_sweep.py
```

---

## Mod 3D Stampabili per il Raffreddamento (`3d_mods/`)

Per setup dual-GPU stretti raffreddati ad aria (es. doppia Gigabyte RTX 3090 con fessura di 2–3 mm), la cartella `3d_mods/` include modelli **OpenSCAD** parametrici (da stampare in **PETG/ASA/ABS**, senza supporti):

- **[`3d_mods/gigabyte_3090_flat_tail_fan_bracket.scad`](3d_mods/gigabyte_3090_flat_tail_fan_bracket.scad)** — Staffa liscia minimalista da `4mm` per ventola `120mm` con alette M3 anti-sag integrate (niente imbuto, stampa in ~15 min).
- **[`3d_mods/gigabyte_3090_antisag_fan_mount.scad`](3d_mods/gigabyte_3090_antisag_fan_mount.scad)** — Supporto compatto verticale da `120mm` in coda alle GPU + micro-convogliatore focalizzato da `24mm` (`Ø114mm → 110×45mm`) fissato direttamente ai **fori M3 anti-sag** tramite 2 staffe a L piatte ([schema](3d_mods/tail_fan_diagram.svg)).
- **[`3d_mods/gpu_120mm_duct.scad`](3d_mods/gpu_120mm_duct.scad)** — Convogliatore parametrico `120mm` laterale/frontale (`85mm` con aletta raddrizzatrice interna).

<p align="center">
  <img src="3d_mods/tail_fan_diagram.svg" alt="Vista laterale ventola 120mm montata sui fori anti-sag M3 in coda alle GPU" width="90%">
</p>

---

## Cercasi Rig della Community (`2× 5080`, `2× 5090`, `4090` e Setup Misti!)

Questo è un laboratorio aperto e sperimentale per **smanettoni multi-GPU**: più i setup sono estremi o strani, meglio è!
Se hai **2× RTX 5080**, **2× RTX 5090**, **2× RTX 4090**, oppure **rig misti** (es. `5090 + 3090`, `4090 + 3060`, blower + triventola, slot PCIe stretti):

1. Lancia uno sweep con `gpu_power_sweep.py` (solo `stdlib` + `nvidia-smi`, ripristina i limiti originali all'uscita).
2. Apri una **[Issue "Submit Rig Benchmark"](../../issues/new?template=submit_rig_benchmark.md)** o una PR allegando `results/<tag>_report.json` + `results/<tag>_telemetry_1hz.csv` e due righe su case e ventole.

> **AI Agents Welcome:** Non hai voglia di farlo a mano? Passa questo repo al tuo agente AI preferito e fagli lanciare `probe`, eseguire lo `sweep` e preparare Issue o PR con i risultati!

Ogni test verificato verrà aggiunto alla tabella comparativa e alla formula normalizzata!

---

## Licenza

[MIT](LICENSE)
