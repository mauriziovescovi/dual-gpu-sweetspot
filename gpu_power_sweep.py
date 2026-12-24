#!/usr/bin/env python3
"""
Dual-GPU Asymmetric Power Limit Sweep & Acoustic-Thermal Sweet Spot Finder.

Zero-dependency tool (Python 3 stdlib + nvidia-smi) to:
1. Sweep asymmetric GPU power limits (in Watts or % of stock TDP) on
   OpenAI-compatible LLM endpoints with cache-busted long prefill + decode.
2. Sample 1 Hz GPU telemetry (temperature, power draw, utilization, fan speed,
   SM/mem clocks) with drift-corrected timing and automatic power-limit restore
   on exit, SIGINT, or SIGTERM.
3. Automatically detect the VBIOS fan "acoustic knee" (plateau -> step-up),
   fit linear & logarithmic prefill scaling curves (raw & % TDP normalized),
   quantify inter-GPU thermal coupling (ΔT), and identify the acoustic-thermal
   sweet spot.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class GPUInfo:
    index: int
    name: str
    power_limit_w: float
    power_default_w: float
    power_min_w: float
    power_max_w: float
    temp_c: float | None = None
    fan_pct: float | None = None
    sub_device_id: str | None = None
    vbios_version: str | None = None
    pci_bus_id: str | None = None
    pcie_link: str | None = None


_SUBVENDOR_MAP = {
    "10DE": "NVIDIA",
    "1458": "Gigabyte",
    "1043": "ASUS",
    "1462": "MSI",
    "3842": "EVGA",
    "196E": "PNY",
    "1569": "Palit",
    "10B0": "Gainward",
    "19DA": "Zotac",
}


def _decode_subvendor(sub_device_id: str | None) -> str:
    if not sub_device_id or len(sub_device_id) < 4:
        return "Unknown"
    vid = sub_device_id[-4:].upper()
    return _SUBVENDOR_MAP.get(vid, f"0x{vid}")


@dataclass
class TelemetrySample:
    timestamp_iso: str
    t_rel_s: float
    phase: str  # "idle" | "run" | "cooldown"
    config_id: str
    run_idx: int
    gpu_idx: int
    temp_c: float | None
    power_w: float | None
    util_pct: float | None
    fan_pct: float | None
    sm_mhz: float | None
    mem_mhz: float | None


@dataclass
class RunMetrics:
    config_id: str
    pl_map: dict[int, int]
    run_idx: int
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    total_s: float
    prefill_tok_s: float
    decode_tok_s: float
    prefill_source: str  # "timings" | "ttft_estimate"
    decode_source: str   # "timings" | "stream_estimate"
    gpu_stats: dict[int, dict[str, float | None]] = field(default_factory=dict)


@dataclass
class AcousticKnee:
    gpu_idx: int
    t_knee_c: float | None
    fan_floor_pct: float | None
    fan_post_knee_pct: float | None
    zero_rpm_max_temp_c: float | None
    method: str
    temp_fan_curve: list[dict[str, float]] = field(default_factory=list)


@dataclass
class CurveFit:
    model: str  # "linear" | "logarithmic"
    slope: float
    intercept: float
    r_squared: float
    max_rel_err_pct: float
    mean_rel_err_pct: float
    equation: str


# ---------------------------------------------------------------------------
# nvidia-smi Helpers & Safety Restore
# ---------------------------------------------------------------------------

def _parse_float(val: str) -> float | None:
    s = val.strip()
    if not s or s.startswith("["):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return proc.stdout


def query_gpus() -> list[GPUInfo]:
    """Query static + initial dynamic GPU metadata via nvidia-smi."""
    fields = [
        "index",
        "name",
        "power.limit",
        "power.default_limit",
        "power.min_limit",
        "power.max_limit",
        "temperature.gpu",
        "fan.speed",
        "pci.sub_device_id",
        "vbios_version",
        "pci.bus_id",
        "pcie.link.gen.max",
        "pcie.link.width.max",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    ]
    out = _run_cmd([
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[GPUInfo] = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        sub_id = parts[8] if len(parts) > 8 and not parts[8].startswith("[") else None
        vbios = parts[9] if len(parts) > 9 and not parts[9].startswith("[") else None
        bus_id = parts[10] if len(parts) > 10 and not parts[10].startswith("[") else None
        gen_max = parts[11] if len(parts) > 11 and not parts[11].startswith("[") else None
        wid_max = parts[12] if len(parts) > 12 and not parts[12].startswith("[") else None
        gen_cur = parts[13] if len(parts) > 13 and not parts[13].startswith("[") else None
        wid_cur = parts[14] if len(parts) > 14 and not parts[14].startswith("[") else None
        if gen_max and wid_max and gen_cur and wid_cur:
            pcie = f"PCIe cur=Gen{gen_cur} x{wid_cur} (max Gen{gen_max} x{wid_max})"
        elif gen_max and wid_max:
            pcie = f"PCIe max=Gen{gen_max} x{wid_max}"
        else:
            pcie = None
        gpus.append(
            GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                power_limit_w=float(parts[2]),
                power_default_w=float(parts[3]),
                power_min_w=float(parts[4]),
                power_max_w=float(parts[5]),
                temp_c=_parse_float(parts[6]),
                fan_pct=_parse_float(parts[7]),
                sub_device_id=sub_id,
                vbios_version=vbios,
                pci_bus_id=bus_id,
                pcie_link=pcie,
            )
        )
    return gpus


def sample_telemetry_once() -> dict[int, dict[str, float | None]]:
    """Take a single snapshot of dynamic GPU telemetry."""
    fields = [
        "index",
        "temperature.gpu",
        "power.draw",
        "utilization.gpu",
        "fan.speed",
        "clocks.sm",
        "clocks.mem",
    ]
    out = _run_cmd([
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ], timeout=5.0)
    result: dict[int, dict[str, float | None]] = {}
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0])
        result[idx] = {
            "temp_c": _parse_float(parts[1]),
            "power_w": _parse_float(parts[2]),
            "util_pct": _parse_float(parts[3]),
            "fan_pct": _parse_float(parts[4]),
            "sm_mhz": _parse_float(parts[5]),
            "mem_mhz": _parse_float(parts[6]),
        }
    return result


class PowerLimitManager:
    """Sets GPU power limits and guarantees restoration on exit/signal."""

    def __init__(self, gpus: list[GPUInfo], use_sudo: bool | None = None, dry_run: bool = False):
        self.gpus = {g.index: g for g in gpus}
        self.original_limits: dict[int, int] = {
            g.index: int(round(g.power_limit_w)) for g in gpus
        }
        self.dry_run = dry_run
        if use_sudo is None:
            self.use_sudo = os.geteuid() != 0
        else:
            self.use_sudo = use_sudo
        self._restored = False
        self._lock = threading.Lock()

    def _nvidia_smi_prefix(self) -> list[str]:
        return ["sudo", "-n", "nvidia-smi"] if self.use_sudo else ["nvidia-smi"]

    def check_permissions(self) -> None:
        if self.dry_run:
            return
        if self.use_sudo:
            try:
                _run_cmd(["sudo", "-n", "nvidia-smi", "-L"], timeout=5.0)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    "Passwordless sudo for nvidia-smi failed. Run as root or configure "
                    "NOPASSWD for nvidia-smi (or pass --dry-run)."
                ) from exc

    def set_limit(self, gpu_idx: int, watts: int) -> int:
        info = self.gpus[gpu_idx]
        clamped = max(int(math.ceil(info.power_min_w)), min(int(math.floor(info.power_max_w)), watts))
        if clamped != watts:
            print(
                f"[WARN] GPU {gpu_idx} requested {watts}W clamped to [{info.power_min_w:.0f}, "
                f"{info.power_max_w:.0f}] -> {clamped}W",
                file=sys.stderr,
            )
        if not self.dry_run:
            _run_cmd(self._nvidia_smi_prefix() + ["-i", str(gpu_idx), "-pl", str(clamped)])
        return clamped

    def set_limits(self, pl_map: dict[int, int]) -> dict[int, int]:
        applied: dict[int, int] = {}
        for idx, watts in sorted(pl_map.items()):
            applied[idx] = self.set_limit(idx, watts)
        return applied

    def restore(self) -> None:
        with self._lock:
            if self._restored:
                return
            self._restored = True
            for idx, orig_w in sorted(self.original_limits.items()):
                try:
                    if not self.dry_run:
                        _run_cmd(self._nvidia_smi_prefix() + ["-i", str(idx), "-pl", str(orig_w)])
                    print(f"[RESTORE] GPU {idx} power limit restored to {orig_w}W")
                except Exception as exc:
                    print(f"[ERROR] Failed to restore GPU {idx} to {orig_w}W: {exc}", file=sys.stderr)

    def install_handlers(self) -> None:
        atexit.register(self.restore)

        def _handle_sig(signum: int, _frame: Any) -> None:
            print(f"\n[SIGNAL {signum}] Restoring original GPU power limits...", file=sys.stderr)
            self.restore()
            sys.exit(128 + signum)

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)


# ---------------------------------------------------------------------------
# 1 Hz Telemetry Sampler Thread
# ---------------------------------------------------------------------------

class TelemetrySampler:
    """Drift-corrected 1 Hz nvidia-smi telemetry sampler."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.samples: list[TelemetrySample] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._phase = "idle"
        self._config_id = "baseline"
        self._run_idx = 0

    def set_context(self, phase: str, config_id: str, run_idx: int) -> None:
        with self._lock:
            self._phase = phase
            self._config_id = config_id
            self._run_idx = run_idx

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="telemetry-1hz")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
            with self._lock:
                phase = self._phase
                config_id = self._config_id
                run_idx = self._run_idx
            try:
                snap = sample_telemetry_once()
                with self._lock:
                    for gpu_idx, vals in sorted(snap.items()):
                        self.samples.append(
                            TelemetrySample(
                                timestamp_iso=now_iso,
                                t_rel_s=round(now_mono - self._t0, 3),
                                phase=phase,
                                config_id=config_id,
                                run_idx=run_idx,
                                gpu_idx=gpu_idx,
                                temp_c=vals["temp_c"],
                                power_w=vals["power_w"],
                                util_pct=vals["util_pct"],
                                fan_pct=vals["fan_pct"],
                                sm_mhz=vals["sm_mhz"],
                                mem_mhz=vals["mem_mhz"],
                            )
                        )
            except Exception as exc:
                print(f"[WARN] Telemetry sample failed: {exc}", file=sys.stderr)

            next_tick += self.interval_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            else:
                next_tick = time.monotonic()

    def samples_for(self, config_id: str, run_idx: int) -> list[TelemetrySample]:
        with self._lock:
            return [
                s for s in self.samples
                if s.config_id == config_id and s.run_idx == run_idx and s.phase == "run"
            ]


# ---------------------------------------------------------------------------
# OpenAI-Compatible LLM Client & Long Prefill Prompt
# ---------------------------------------------------------------------------

_CODE_BLOCK_TEMPLATE = '''
class AsyncPipelineStage_{n}:
    """Deterministic stage {n} for distributed telemetry & tensor scheduling."""
    def __init__(self, stage_id: int, capacity: int = 4096, weight_decay: float = 0.01):
        self.stage_id = stage_id
        self.capacity = capacity
        self.weight_decay = weight_decay
        self.ring_buffer = [0.0] * 64
        self.metrics = {{"processed": 0, "dropped": 0, "latency_ms": 0.0}}

    def step(self, batch_idx: int, values: list[float]) -> dict[str, float]:
        acc = 0.0
        for idx, v in enumerate(values):
            scaled = (v * (1.0 - self.weight_decay)) + ((idx + batch_idx) % 17) * 0.001
            self.ring_buffer[idx % 64] = scaled
            acc += scaled
        self.metrics["processed"] += len(values)
        return {{"stage": float(self.stage_id), "sum": acc, "norm": acc / max(1, len(values))}}
'''


def build_long_prefill_prompt(target_chars: int, run_nonce: str) -> str:
    """
    Build a deterministic, cache-busted long coding prompt.
    Putting the unique run_nonce at the very beginning prevents KV prefix caching
    from skipping prefill on consecutive runs.
    """
    header = (
        f"[Benchmark Run ID: {run_nonce}]\n"
        "You are a senior systems & performance engineer. Carefully inspect the entire "
        "Python codebase below, identify any subtle numerical stability issues, ring-buffer "
        "aliasing bugs, or scheduling bottlenecks, and then write a concise, structured "
        "architectural review with concrete patches.\n\n"
    )
    footer = (
        "\n\nWrite an exhaustive, line-by-line technical audit covering every single class "
        "above, with detailed refactoring patches, memory-layout calculations, and unit test "
        "cases for each stage. Be thorough and do not abbreviate."
    )
    chunks = [header]
    total = len(header) + len(footer)
    idx = 0
    while total < target_chars:
        block = _CODE_BLOCK_TEMPLATE.format(n=idx)
        chunks.append(block)
        total += len(block)
        idx += 1
    chunks.append(footer)
    return "".join(chunks)[:target_chars]


def discover_model(base_url: str, timeout: float = 10.0) -> str:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}")
    return str(models[0]["id"])


def run_llm_benchmark(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    api_mode: str = "chat",
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """
    Send a streaming request to an OpenAI-compatible endpoint and measure
    prefill & decode throughput accurately.
    """
    base = base_url.rstrip("/")
    if api_mode == "chat":
        url = f"{base}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    else:
        url = f"{base}/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.monotonic()
    t_first_token: float | None = None
    chunk_count = 0
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]

            choices = evt.get("choices") or []
            if choices:
                c0 = choices[0]
                delta = c0.get("delta") or {}
                text_piece = delta.get("content") or delta.get("reasoning_content") or c0.get("text") or ""
                if text_piece:
                    if t_first_token is None:
                        t_first_token = time.monotonic()
                    chunk_count += 1

    t_end = time.monotonic()
    if t_first_token is None:
        t_first_token = t_end

    ttft_s = max(1e-6, t_first_token - t_start)
    total_s = max(1e-6, t_end - t_start)
    decode_s = max(1e-6, t_end - t_first_token)

    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or max(1, len(prompt) // 4))
    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or max(1, chunk_count))

    if timings.get("prompt_per_second"):
        prefill_tok_s = float(timings["prompt_per_second"])
        prefill_src = "timings"
    else:
        prefill_tok_s = prompt_tokens / ttft_s
        prefill_src = "ttft_estimate"

    if timings.get("predicted_per_second"):
        decode_tok_s = float(timings["predicted_per_second"])
        decode_src = "timings"
    else:
        decode_tok_s = max(1, completion_tokens - 1) / decode_s if completion_tokens > 1 else completion_tokens / decode_s
        decode_src = "stream_estimate"

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "prefill_source": prefill_src,
        "decode_source": decode_src,
    }


# ---------------------------------------------------------------------------
# Analysis: Acoustic Knee, Curve Fitting, Thermal Coupling, Sweet Spot
# ---------------------------------------------------------------------------

def detect_acoustic_knee(samples: list[TelemetrySample], gpu_idx: int) -> AcousticKnee:
    """
    Detect the VBIOS fan acoustic knee for a given GPU from 1 Hz telemetry.

    1. Aggregates active fan samples (fan_pct > 0) by 1 °C temperature bin
       using the median fan speed at each temperature.
    2. Tracks the zero-RPM ceiling (highest temp where median fan_pct == 0).
    3. Finds the active acoustic floor (lowest stable fan plateau > 0%) and
       detects the first temperature T_knee where median fan speed steps up
       by >= 3.0% above the floor (and stays elevated).
    4. Falls back to piecewise 2-segment linear error minimization if the curve
       ramps smoothly without a discrete step.
    """
    gpu_samples = [
        s for s in samples
        if s.gpu_idx == gpu_idx and s.phase != "cooldown" and s.temp_c is not None and s.fan_pct is not None
    ]
    if not gpu_samples:
        return AcousticKnee(gpu_idx, None, None, None, None, "no_fan_data")

    by_temp: dict[int, list[float]] = {}
    for s in gpu_samples:
        t_bin = int(round(s.temp_c))  # type: ignore[arg-type]
        by_temp.setdefault(t_bin, []).append(float(s.fan_pct))  # type: ignore[arg-type]

    curve = [
        {"temp_c": float(t), "fan_pct": round(statistics.median(fans), 2), "n": float(len(fans))}
        for t, fans in sorted(by_temp.items())
    ]

    zero_temps = [pt["temp_c"] for pt in curve if pt["fan_pct"] <= 0.5]
    zero_rpm_max = max(zero_temps) if zero_temps else None

    active = [pt for pt in curve if pt["fan_pct"] > 0.5]
    if len(active) < 2:
        floor = active[0]["fan_pct"] if active else None
        return AcousticKnee(gpu_idx, None, floor, None, zero_rpm_max, "insufficient_active_points", curve)

    # Estimate acoustic floor from the lower 1/3 of active temperature bins
    n_low = max(1, min(len(active), max(2, len(active) // 3)))
    low_fans = [pt["fan_pct"] for pt in active[:n_low]]
    floor_pct = round(statistics.median(low_fans), 2)
    is_flat_floor = (max(low_fans) - min(low_fans)) <= 1.5

    # Step detection: discrete VBIOS plateau jump (>= 3% above flat floor, or sharp local jump >= 2.5%)
    for i, pt in enumerate(active):
        local_jump = (pt["fan_pct"] - active[i - 1]["fan_pct"]) if i > 0 else 0.0
        if pt["fan_pct"] >= floor_pct + 3.0 and (is_flat_floor or local_jump >= 2.5):
            # Verify it isn't a single-sample transient if more points exist
            if i + 1 < len(active) and active[i + 1]["fan_pct"] < floor_pct + 2.0:
                continue
            return AcousticKnee(
                gpu_idx=gpu_idx,
                t_knee_c=pt["temp_c"],
                fan_floor_pct=floor_pct,
                fan_post_knee_pct=pt["fan_pct"],
                zero_rpm_max_temp_c=zero_rpm_max,
                method="plateau_step",
                temp_fan_curve=curve,
            )

    # Fallback: piecewise 2-segment linear split minimizing SSE, only if a real slope knee exists
    if len(active) >= 4:
        xs = [pt["temp_c"] for pt in active]
        ys = [pt["fan_pct"] for pt in active]
        best_sse = float("inf")
        best_idx = -1
        for split in range(2, len(active) - 1):
            sse = _segment_sse(xs[:split], ys[:split]) + _segment_sse(xs[split:], ys[split:])
            if sse < best_sse:
                best_sse = sse
                best_idx = split
        if best_idx > 0:
            slope_pre = _segment_slope(xs[:best_idx], ys[:best_idx])
            slope_post = _segment_slope(xs[best_idx:], ys[best_idx:])
            if (ys[-1] - ys[0]) >= 8.0 and (slope_post - slope_pre) >= 0.35:
                return AcousticKnee(
                    gpu_idx=gpu_idx,
                    t_knee_c=xs[best_idx],
                    fan_floor_pct=floor_pct,
                    fan_post_knee_pct=ys[best_idx],
                    zero_rpm_max_temp_c=zero_rpm_max,
                    method="piecewise_linear",
                    temp_fan_curve=curve,
                )

    return AcousticKnee(
        gpu_idx=gpu_idx,
        t_knee_c=None,
        fan_floor_pct=floor_pct,
        fan_post_knee_pct=None,
        zero_rpm_max_temp_c=zero_rpm_max,
        method="flat_floor_never_exceeded",
        temp_fan_curve=curve,
    )


def _segment_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 1e-12 else 0.0


def _segment_sse(xs: list[float], ys: list[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 1e-12 else 0.0
    intercept = my - slope * mx
    return sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))


def fit_ols(xs: list[float], ys: list[float], mode: str = "linear") -> CurveFit | None:
    """Exact 2-parameter OLS fit for y = a*x + b ('linear') or y = a*ln(x) + b ('logarithmic')."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    if mode == "logarithmic":
        if any(x <= 0 for x in xs):
            return None
        tx = [math.log(x) for x in xs]
    else:
        tx = list(xs)

    mx = statistics.mean(tx)
    my = statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in tx)
    if denom <= 1e-12:
        return None

    slope = sum((x - mx) * (y - my) for x, y in zip(tx, ys)) / denom
    intercept = my - slope * mx

    preds = [slope * x + intercept for x in tx]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    rel_errs = [abs(y - p) / abs(y) * 100.0 for y, p in zip(ys, preds) if abs(y) > 1e-9]
    max_err = max(rel_errs) if rel_errs else 0.0
    mean_err = statistics.mean(rel_errs) if rel_errs else 0.0

    sign = "+" if intercept >= 0 else "-"
    if mode == "logarithmic":
        eq = f"y = {slope:.2f} * ln(x) {sign} {abs(intercept):.2f}"
    else:
        eq = f"y = {slope:.3f} * x {sign} {abs(intercept):.2f}"

    return CurveFit(
        model=mode,
        slope=round(slope, 4),
        intercept=round(intercept, 4),
        r_squared=round(r2, 6),
        max_rel_err_pct=round(max_err, 3),
        mean_rel_err_pct=round(mean_err, 3),
        equation=eq,
    )


def summarize_config_runs(
    runs: list[RunMetrics],
    gpus: list[GPUInfo],
    knees: dict[int, AcousticKnee],
) -> list[dict[str, Any]]:
    """Aggregate multi-run metrics per (PL0, PL1, ...) configuration."""
    grouped: dict[str, list[RunMetrics]] = {}
    for r in runs:
        grouped.setdefault(r.config_id, []).append(r)

    gpu_map = {g.index: g for g in gpus}
    summaries: list[dict[str, Any]] = []

    for cid, grp in grouped.items():
        pl_map = grp[0].pl_map
        total_pl = sum(pl_map.values())
        tdp_pct_map = {
            idx: round(w / gpu_map[idx].power_default_w * 100.0, 1)
            for idx, w in pl_map.items()
            if idx in gpu_map
        }
        prefills = [r.prefill_tok_s for r in grp]
        decodes = [r.decode_tok_s for r in grp]

        per_gpu: dict[int, dict[str, float | None]] = {}
        knee_ok = True
        max_overshoot = 0.0

        for idx in sorted(pl_map.keys()):
            max_temps = [r.gpu_stats[idx]["temp_max_c"] for r in grp if idx in r.gpu_stats and r.gpu_stats[idx].get("temp_max_c") is not None]
            avg_temps = [r.gpu_stats[idx]["temp_avg_c"] for r in grp if idx in r.gpu_stats and r.gpu_stats[idx].get("temp_avg_c") is not None]
            max_fans = [r.gpu_stats[idx]["fan_max_pct"] for r in grp if idx in r.gpu_stats and r.gpu_stats[idx].get("fan_max_pct") is not None]
            avg_pows = [r.gpu_stats[idx]["power_avg_w"] for r in grp if idx in r.gpu_stats and r.gpu_stats[idx].get("power_avg_w") is not None]

            t_peak = round(max(max_temps), 1) if max_temps else None
            t_avg = round(statistics.mean(avg_temps), 1) if avg_temps else None
            f_peak = round(max(max_fans), 1) if max_fans else None
            p_avg = round(statistics.mean(avg_pows), 1) if avg_pows else None

            knee = knees.get(idx)
            if knee and knee.t_knee_c is not None and t_peak is not None:
                if t_peak >= knee.t_knee_c:
                    knee_ok = False
                    max_overshoot = max(max_overshoot, t_peak - knee.t_knee_c)

            per_gpu[idx] = {
                "pl_w": pl_map[idx],
                "pl_pct_tdp": tdp_pct_map.get(idx),
                "temp_peak_c": t_peak,
                "temp_avg_c": t_avg,
                "fan_peak_pct": f_peak,
                "power_avg_w": p_avg,
            }

        delta_t_peak = None
        if 0 in per_gpu and 1 in per_gpu:
            t0 = per_gpu[0]["temp_peak_c"]
            t1 = per_gpu[1]["temp_peak_c"]
            if t0 is not None and t1 is not None:
                delta_t_peak = round(t1 - t0, 1)

        summaries.append({
            "config_id": cid,
            "pl_map": pl_map,
            "total_pl_w": total_pl,
            "tdp_pct_map": tdp_pct_map,
            "n_runs": len(grp),
            "prefill_mean_tok_s": round(statistics.mean(prefills), 2),
            "prefill_std_tok_s": round(statistics.stdev(prefills), 2) if len(prefills) > 1 else 0.0,
            "decode_mean_tok_s": round(statistics.mean(decodes), 2),
            "decode_std_tok_s": round(statistics.stdev(decodes), 2) if len(decodes) > 1 else 0.0,
            "per_gpu": per_gpu,
            "delta_t_gpu1_minus_gpu0_c": delta_t_peak,
            "below_acoustic_knee": knee_ok,
            "knee_overshoot_c": round(max_overshoot, 1),
        })

    return summaries


def compute_analysis(
    gpus: list[GPUInfo],
    runs: list[RunMetrics],
    samples: list[TelemetrySample],
) -> dict[str, Any]:
    """Run full acoustic knee, curve fitting, thermal coupling, and sweet-spot analysis."""
    knees = {g.index: detect_acoustic_knee(samples, g.index) for g in gpus}
    summaries = summarize_config_runs(runs, gpus, knees)

    # Identify stock-closest reference for normalized % metrics
    gpu_map = {g.index: g for g in gpus}
    stock_total = sum(g.power_default_w for g in gpus)
    ref_cfg = min(summaries, key=lambda c: abs(c["total_pl_w"] - stock_total)) if summaries else None
    ref_prefill = ref_cfg["prefill_mean_tok_s"] if ref_cfg else None

    for c in summaries:
        if ref_prefill and ref_prefill > 0:
            c["prefill_pct_vs_ref"] = round(c["prefill_mean_tok_s"] / ref_prefill * 100.0, 2)
        else:
            c["prefill_pct_vs_ref"] = None

    # Fit curves on primary swept GPU (whichever GPU has >1 distinct PL value)
    fits: dict[str, Any] = {}
    for g in gpus:
        # Group by other GPUs' fixed PLs and pick the largest slice
        by_other: dict[tuple[tuple[int, int], ...], list[dict[str, Any]]] = {}
        for c in summaries:
            other_key = tuple(sorted((k, v) for k, v in c["pl_map"].items() if k != g.index))
            by_other.setdefault(other_key, []).append(c)
        if not by_other:
            continue
        best_slice = max(by_other.values(), key=len)
        distinct_pls = {c["pl_map"][g.index] for c in best_slice}
        if len(distinct_pls) >= 2:
            best_slice_sorted = sorted(best_slice, key=lambda c: c["pl_map"][g.index])
            xs_w = [float(c["pl_map"][g.index]) for c in best_slice_sorted]
            xs_pct = [float(c["pl_map"][g.index]) / g.power_default_w * 100.0 for c in best_slice_sorted]
            ys = [float(c["prefill_mean_tok_s"]) for c in best_slice_sorted]
            ys_pct = [y / ref_prefill * 100.0 for y in ys] if ref_prefill else []

            fits[f"gpu{g.index}_watts_to_tok_s"] = {
                "linear": dataclasses.asdict(f) if (f := fit_ols(xs_w, ys, "linear")) else None,
                "logarithmic": dataclasses.asdict(f) if (f := fit_ols(xs_w, ys, "logarithmic")) else None,
                "fixed_other_gpus": {k: v for k, v in best_slice_sorted[0]["pl_map"].items() if k != g.index},
            }
            if ys_pct:
                fits[f"gpu{g.index}_pct_tdp_to_pct_prefill"] = {
                    "linear": dataclasses.asdict(f) if (f := fit_ols(xs_pct, ys_pct, "linear")) else None,
                    "logarithmic": dataclasses.asdict(f) if (f := fit_ols(xs_pct, ys_pct, "logarithmic")) else None,
                }

    # Sweet spot selection:
    # 1. Prefer configs staying below acoustic knee on all GPUs, maximizing prefill_mean_tok_s
    # 2. Tie-break by lowest total power limit
    quiet_configs = [c for c in summaries if c["below_acoustic_knee"]]
    if quiet_configs:
        sweet_spot = max(quiet_configs, key=lambda c: (c["prefill_mean_tok_s"], -c["total_pl_w"]))
        sweet_reason = "Highest prefill throughput while keeping all GPUs below their VBIOS acoustic knee."
    elif summaries:
        sweet_spot = min(summaries, key=lambda c: (c["knee_overshoot_c"], -c["prefill_mean_tok_s"], c["total_pl_w"]))
        sweet_reason = "All configs reached acoustic knee; selected minimum overshoot with highest prefill."
    else:
        sweet_spot = None
        sweet_reason = "No runs available."

    # Efficiency sweet spot: >= 98% of reference prefill with lowest total power cap
    eff_candidates = [
        c for c in summaries
        if c.get("prefill_pct_vs_ref") is not None and c["prefill_pct_vs_ref"] >= 98.0
    ]
    if eff_candidates:
        eff_spot = min(eff_candidates, key=lambda c: (c["total_pl_w"], -c["prefill_mean_tok_s"]))
    else:
        eff_spot = sweet_spot

    # Idle thermal delta baseline
    idle_samples = [s for s in samples if s.phase == "idle" and s.temp_c is not None]
    idle_temps: dict[int, float] = {}
    for g in gpus:
        vals = [float(s.temp_c) for s in idle_samples if s.gpu_idx == g.index]  # type: ignore[arg-type]
        if vals:
            idle_temps[g.index] = round(statistics.mean(vals), 1)
    delta_t_idle = round(idle_temps[1] - idle_temps[0], 1) if (0 in idle_temps and 1 in idle_temps) else None

    return {
        "gpus": [dataclasses.asdict(g) for g in gpus],
        "acoustic_knees": {str(k): dataclasses.asdict(v) for k, v in knees.items()},
        "idle_temps_c": idle_temps,
        "delta_t_idle_gpu1_minus_gpu0_c": delta_t_idle,
        "reference_config_id": ref_cfg["config_id"] if ref_cfg else None,
        "configs": summaries,
        "curve_fits": fits,
        "sweet_spot": {
            "config": sweet_spot,
            "reason": sweet_reason,
            "efficiency_config": eff_spot,
            "efficiency_reason": "Lowest total power cap achieving >= 98.0% of reference prefill.",
        },
    }


# ---------------------------------------------------------------------------
# Grid Parsing & Cooldown
# ---------------------------------------------------------------------------

def parse_power_configs(
    gpus: list[GPUInfo],
    pl0_arg: str | None,
    pl1_arg: str | None,
    pct0_arg: str | None,
    pct1_arg: str | None,
    pairs_arg: str | None,
) -> list[dict[int, int]]:
    """Build ordered list of {gpu_idx: watts} configurations to sweep."""
    if pairs_arg:
        configs: list[dict[int, int]] = []
        for pair in pairs_arg.split(","):
            parts = [int(x.strip()) for x in pair.split(":") if x.strip()]
            if len(parts) != len(gpus):
                raise ValueError(f"--pairs entry '{pair}' must have {len(gpus)} values separated by ':'")
            configs.append({g.index: parts[i] for i, g in enumerate(gpus)})
        return configs

    def _resolve_axis(gpu: GPUInfo, w_arg: str | None, p_arg: str | None) -> list[int]:
        if w_arg:
            return [int(round(float(x.strip()))) for x in w_arg.split(",") if x.strip()]
        if p_arg:
            return [int(round(gpu.power_default_w * float(x.strip()) / 100.0)) for x in p_arg.split(",") if x.strip()]
        return [int(round(gpu.power_limit_w))]

    if len(gpus) == 1:
        vals0 = _resolve_axis(gpus[0], pl0_arg, pct0_arg)
        return [{gpus[0].index: w} for w in vals0]

    vals0 = _resolve_axis(gpus[0], pl0_arg, pct0_arg)
    vals1 = _resolve_axis(gpus[1], pl1_arg, pct1_arg)
    configs = []
    for w0 in vals0:
        for w1 in vals1:
            cfg = {gpus[0].index: w0, gpus[1].index: w1}
            for extra_g in gpus[2:]:
                cfg[extra_g.index] = int(round(extra_g.power_limit_w))
            configs.append(cfg)
    return configs


def wait_for_cooldown(
    target_temp_c: float | None,
    min_wait_s: float,
    timeout_s: float,
) -> None:
    """Wait at least min_wait_s and optionally until all GPUs drop <= target_temp_c."""
    t0 = time.monotonic()
    if min_wait_s > 0:
        time.sleep(min_wait_s)
    if target_temp_c is None:
        return
    while (time.monotonic() - t0) < timeout_s:
        snap = sample_telemetry_once()
        temps = [v["temp_c"] for v in snap.values() if v["temp_c"] is not None]
        if temps and max(temps) <= target_temp_c:
            return
        time.sleep(2.0)


# ---------------------------------------------------------------------------
# Output Formatting & Persistence
# ---------------------------------------------------------------------------

def print_analysis_report(analysis: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("DUAL-GPU ASYMMETRIC POWER SWEEP — ANALYSIS REPORT")
    print("=" * 78)

    for g in analysis["gpus"]:
        vendor = _decode_subvendor(g.get("sub_device_id"))
        extras = []
        if g.get("sub_device_id"):
            extras.append(f"{vendor} {g['sub_device_id']}")
        if g.get("vbios_version"):
            extras.append(f"VBIOS {g['vbios_version']}")
        if g.get("pcie_link"):
            extras.append(g["pcie_link"])
        extra_str = f" [{', '.join(extras)}]" if extras else ""
        print(
            f"GPU {g['index']}: {g['name']}{extra_str} | stock={g['power_default_w']:.0f}W "
            f"| range=[{g['power_min_w']:.0f}W, {g['power_max_w']:.0f}W]"
        )

    if analysis.get("delta_t_idle_gpu1_minus_gpu0_c") is not None:
        print(f"Idle temps: {analysis['idle_temps_c']} | ΔT_idle (GPU1 - GPU0) = {analysis['delta_t_idle_gpu1_minus_gpu0_c']:+.1f} °C")

    print("\n--- VBIOS Acoustic Knees ---")
    for k, knee in analysis["acoustic_knees"].items():
        print(
            f"GPU {k}: T_knee={knee['t_knee_c']} °C | floor={knee['fan_floor_pct']}% "
            f"| post_knee={knee['fan_post_knee_pct']}% | zero_rpm_max={knee['zero_rpm_max_temp_c']} °C "
            f"| method={knee['method']}"
        )

    print("\n--- Configuration Sweep Summary ---")
    header = f"{'Config':<14} {'TotalW':>6} {'Prefill':>10} {'%Ref':>7} {'Decode':>9} {'GPU0(T/F)':>12} {'GPU1(T/F)':>12} {'ΔT':>6} {'Quiet':>6}"
    print(header)
    print("-" * len(header))
    for c in analysis["configs"]:
        g0 = c["per_gpu"].get(0) or c["per_gpu"].get("0") or {}
        g1 = c["per_gpu"].get(1) or c["per_gpu"].get("1") or {}
        g0_str = f"{g0.get('temp_peak_c', '-')}/{g0.get('fan_peak_pct', '-')}%"
        g1_str = f"{g1.get('temp_peak_c', '-')}/{g1.get('fan_peak_pct', '-')}%"
        dt_str = f"{c['delta_t_gpu1_minus_gpu0_c']:+.1f}" if c["delta_t_gpu1_minus_gpu0_c"] is not None else "-"
        pct_str = f"{c['prefill_pct_vs_ref']:.1f}%" if c.get("prefill_pct_vs_ref") is not None else "-"
        quiet_str = "YES" if c["below_acoustic_knee"] else f"+{c['knee_overshoot_c']}C"
        print(
            f"{c['config_id']:<14} {c['total_pl_w']:>6} {c['prefill_mean_tok_s']:>10.1f} {pct_str:>7} "
            f"{c['decode_mean_tok_s']:>9.1f} {g0_str:>12} {g1_str:>12} {dt_str:>6} {quiet_str:>6}"
        )

    if analysis["curve_fits"]:
        print("\n--- Predictive Prefill Curves ---")
        for name, fit_group in analysis["curve_fits"].items():
            print(f"[{name}]")
            for kind in ("linear", "logarithmic"):
                f = fit_group.get(kind)
                if f:
                    print(
                        f"  {kind:<12}: {f['equation']} | R²={f['r_squared']:.5f} "
                        f"| max_err={f['max_rel_err_pct']:.2f}% | mean_err={f['mean_rel_err_pct']:.2f}%"
                    )

    sp = analysis.get("sweet_spot", {})
    if sp.get("config"):
        cfg = sp["config"]
        print("\n--- Sweet Spot Recommendation ---")
        print(f"Acoustic Winner : {cfg['config_id']} ({cfg['total_pl_w']}W total) -> {cfg['prefill_mean_tok_s']:.1f} tok/s prefill, {cfg['decode_mean_tok_s']:.1f} tok/s decode")
        print(f"Reason          : {sp['reason']}")
        ecfg = sp.get("efficiency_config")
        if ecfg and ecfg["config_id"] != cfg["config_id"]:
            print(f"Efficiency (>=98%): {ecfg['config_id']} ({ecfg['total_pl_w']}W total) -> {ecfg['prefill_mean_tok_s']:.1f} tok/s ({ecfg.get('prefill_pct_vs_ref')}%)")
            print(f"Reason          : {sp.get('efficiency_reason')}")
    print("=" * 78 + "\n")


def save_outputs(
    out_dir: Path,
    prefix: str,
    samples: list[TelemetrySample],
    runs: list[RunMetrics],
    analysis: dict[str, Any],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{prefix}_telemetry_1hz.csv"
    json_path = out_dir / f"{prefix}_report.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_iso", "t_rel_s", "phase", "config_id", "run_idx",
                "gpu_idx", "temp_c", "power_w", "util_pct", "fan_pct", "sm_mhz", "mem_mhz",
            ],
        )
        writer.writeheader()
        for s in samples:
            writer.writerow(dataclasses.asdict(s))

    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs": [dataclasses.asdict(r) for r in runs],
        "analysis": analysis,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, json_path


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------

def cmd_probe(args: argparse.Namespace) -> int:
    gpus = query_gpus()
    for g in gpus:
        vendor = _decode_subvendor(g.sub_device_id)
        extra = f" [{vendor} {g.sub_device_id}, VBIOS {g.vbios_version}, {g.pcie_link}]" if g.sub_device_id else ""
        print(
            f"GPU {g.index}: {g.name}{extra} | current={g.power_limit_w:.0f}W | "
            f"stock={g.power_default_w:.0f}W | min={g.power_min_w:.0f}W | "
            f"max={g.power_max_w:.0f}W | T={g.temp_c}°C | fan={g.fan_pct}%"
        )
    if args.url:
        try:
            model = discover_model(args.url)
            print(f"Endpoint {args.url} reachable | default model: {model}")
        except Exception as exc:
            print(f"Endpoint {args.url} probe failed: {exc}", file=sys.stderr)
            return 1
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    report_data = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
    gpus = [GPUInfo(**g) for g in report_data["analysis"]["gpus"]]
    runs = [
        RunMetrics(
            **{
                **r,
                "pl_map": {int(k): int(v) for k, v in r["pl_map"].items()},
                "gpu_stats": {int(k): v for k, v in r["gpu_stats"].items()},
            }
        )
        for r in report_data["runs"]
    ]
    samples: list[TelemetrySample] = []
    if args.telemetry_csv:
        with Path(args.telemetry_csv).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                samples.append(
                    TelemetrySample(
                        timestamp_iso=row["timestamp_iso"],
                        t_rel_s=float(row["t_rel_s"]),
                        phase=row["phase"],
                        config_id=row["config_id"],
                        run_idx=int(row["run_idx"]),
                        gpu_idx=int(row["gpu_idx"]),
                        temp_c=float(row["temp_c"]) if row["temp_c"] else None,
                        power_w=float(row["power_w"]) if row["power_w"] else None,
                        util_pct=float(row["util_pct"]) if row["util_pct"] else None,
                        fan_pct=float(row["fan_pct"]) if row["fan_pct"] else None,
                        sm_mhz=float(row["sm_mhz"]) if row["sm_mhz"] else None,
                        mem_mhz=float(row["mem_mhz"]) if row["mem_mhz"] else None,
                    )
                )
    analysis = compute_analysis(gpus, runs, samples)
    print_analysis_report(analysis)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    gpus = query_gpus()
    if not gpus:
        print("No NVIDIA GPUs detected.", file=sys.stderr)
        return 1

    pl_mgr = PowerLimitManager(gpus, dry_run=args.dry_run)
    pl_mgr.check_permissions()
    pl_mgr.install_handlers()

    model = args.model or discover_model(args.url)
    configs = parse_power_configs(gpus, args.pl0, args.pl1, args.pct0, args.pct1, args.pairs)
    print(f"Target model: {model} @ {args.url}")
    print(f"Planned power configurations ({len(configs)}): {configs}")

    sampler = TelemetrySampler(interval_s=1.0)
    sampler.start()
    runs: list[RunMetrics] = []

    try:
        # 1. Idle baseline
        if args.idle_seconds > 0:
            print(f"[IDLE] Sampling {args.idle_seconds}s baseline...")
            sampler.set_context("idle", "baseline", 0)
            time.sleep(args.idle_seconds)

        # 2. Optional warmup (not recorded in curve fit)
        if args.warmup:
            print("[WARMUP] Running 1 warmup request...")
            sampler.set_context("warmup", "warmup", 0)
            wp = build_long_prefill_prompt(min(args.prefill_chars, 20000), uuid.uuid4().hex[:12])
            _ = run_llm_benchmark(args.url, model, wp, max_tokens=64, temperature=args.temperature, api_mode=args.api_mode)

        # 3. Sweep configurations
        for cfg in configs:
            applied = pl_mgr.set_limits(cfg)
            cid = "/".join(f"{applied[g.index]}W" for g in gpus)
            print(f"\n=== Testing config {cid} ===")

            for r_idx in range(1, args.runs_per_point + 1):
                if r_idx > 1 or cfg != configs[0]:
                    sampler.set_context("cooldown", cid, r_idx)
                    wait_for_cooldown(args.cooldown_temp, args.cooldown_seconds, args.cooldown_timeout)

                prompt = build_long_prefill_prompt(args.prefill_chars, f"{cid}-r{r_idx}-{uuid.uuid4().hex[:8]}")
                sampler.set_context("run", cid, r_idx)
                res = run_llm_benchmark(
                    base_url=args.url,
                    model=model,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    api_mode=args.api_mode,
                )
                run_samples = sampler.samples_for(cid, r_idx)
                gpu_stats: dict[int, dict[str, float | None]] = {}
                for g in gpus:
                    gs = [s for s in run_samples if s.gpu_idx == g.index]
                    temps = [s.temp_c for s in gs if s.temp_c is not None]
                    fans = [s.fan_pct for s in gs if s.fan_pct is not None]
                    pows = [s.power_w for s in gs if s.power_w is not None]
                    utils = [s.util_pct for s in gs if s.util_pct is not None]
                    gpu_stats[g.index] = {
                        "temp_max_c": round(max(temps), 1) if temps else None,
                        "temp_avg_c": round(statistics.mean(temps), 1) if temps else None,
                        "fan_max_pct": round(max(fans), 1) if fans else None,
                        "fan_avg_pct": round(statistics.mean(fans), 1) if fans else None,
                        "power_avg_w": round(statistics.mean(pows), 1) if pows else None,
                        "util_avg_pct": round(statistics.mean(utils), 1) if utils else None,
                    }

                rm = RunMetrics(
                    config_id=cid,
                    pl_map=applied,
                    run_idx=r_idx,
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    ttft_s=res["ttft_s"],
                    total_s=res["total_s"],
                    prefill_tok_s=res["prefill_tok_s"],
                    decode_tok_s=res["decode_tok_s"],
                    prefill_source=res["prefill_source"],
                    decode_source=res["decode_source"],
                    gpu_stats=gpu_stats,
                )
                runs.append(rm)
                print(
                    f"  Run {r_idx}/{args.runs_per_point}: "
                    f"prefill={rm.prefill_tok_s:.1f} tok/s ({rm.prompt_tokens} tok, {rm.prefill_source}) | "
                    f"decode={rm.decode_tok_s:.1f} tok/s ({rm.completion_tokens} tok)"
                )
    finally:
        sampler.stop()
        pl_mgr.restore()

    analysis = compute_analysis(gpus, runs, sampler.samples)
    print_analysis_report(analysis)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.tag or f"sweep_{stamp}"
    csv_path, json_path = save_outputs(Path(args.out_dir), prefix, sampler.samples, runs, analysis)
    print(f"Saved telemetry CSV: {csv_path}")
    print(f"Saved JSON report:   {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Dual-GPU Asymmetric Power Limit Sweep & Acoustic-Thermal Sweet Spot Finder"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Inspect GPUs and optional LLM endpoint")
    p_probe.add_argument("--url", default=None, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8088/v1)")
    p_probe.set_defaults(func=cmd_probe)

    p_ana = sub.add_parser("analyze", help="Re-run analysis on saved report JSON + telemetry CSV")
    p_ana.add_argument("report_json", help="Path to *_report.json")
    p_ana.add_argument("--telemetry-csv", default=None, help="Path to *_telemetry_1hz.csv")
    p_ana.set_defaults(func=cmd_analyze)

    p_sw = sub.add_parser("sweep", help="Run live power-limit sweep against an LLM endpoint")
    p_sw.add_argument("--url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8088/v1)")
    p_sw.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted)")
    p_sw.add_argument("--api-mode", choices=["chat", "completions"], default="chat")
    p_sw.add_argument("--pl0", default=None, help="Comma-separated Watts for GPU 0 (e.g. 280,300,320,370)")
    p_sw.add_argument("--pl1", default=None, help="Comma-separated Watts for GPU 1 (e.g. 300)")
    p_sw.add_argument("--pct0", default=None, help="Comma-separated %% of stock TDP for GPU 0 (e.g. 75,80,86,100)")
    p_sw.add_argument("--pct1", default=None, help="Comma-separated %% of stock TDP for GPU 1 (e.g. 86)")
    p_sw.add_argument("--pairs", default=None, help="Explicit GPU0:GPU1 pairs (e.g. 370:350,320:300,300:300,280:300)")
    p_sw.add_argument("--prefill-chars", type=int, default=140000, help="Prompt size in chars (~40k tokens)")
    p_sw.add_argument("--max-tokens", type=int, default=512)
    p_sw.add_argument("--temperature", type=float, default=0.7)
    p_sw.add_argument("--runs-per-point", type=int, default=2)
    p_sw.add_argument("--warmup", action="store_true")
    p_sw.add_argument("--idle-seconds", type=int, default=3)
    p_sw.add_argument("--cooldown-seconds", type=float, default=5.0)
    p_sw.add_argument("--cooldown-temp", type=float, default=None, help="Wait until all GPUs <= this °C between runs")
    p_sw.add_argument("--cooldown-timeout", type=float, default=90.0)
    p_sw.add_argument("--out-dir", default="results")
    p_sw.add_argument("--tag", default=None)
    p_sw.add_argument("--dry-run", action="store_true", help="Do not modify GPU power limits via nvidia-smi")
    p_sw.set_defaults(func=cmd_sweep)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
