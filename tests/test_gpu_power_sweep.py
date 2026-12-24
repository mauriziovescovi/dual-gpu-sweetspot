import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gpu_power_sweep as gps


class TestAcousticKneeAndFits(unittest.TestCase):
    def _make_clara_samples(self) -> list[gps.TelemetrySample]:
        samples: list[gps.TelemetrySample] = []
        # Idle zero-RPM
        for t in (42.0, 44.0):
            samples.append(gps.TelemetrySample("2026-12-24T00:00:00Z", 1.0, "idle", "baseline", 0, 0, t, 25.0, 0.0, 0.0, 210.0, 405.0))
        # Acoustic floor 69% up to 65°C, then step to 74% at 66°C+
        for t in range(52, 66):
            samples.append(gps.TelemetrySample("2026-12-24T00:01:00Z", float(t), "run", "320W/300W", 1, 0, float(t), 315.0, 99.0, 69.0, 1800.0, 9500.0))
        for t in (66, 67, 68):
            samples.append(gps.TelemetrySample("2026-12-24T00:02:00Z", float(t), "run", "370W/350W", 1, 0, float(t), 365.0, 99.0, 74.0, 1900.0, 9500.0))
        return samples

    def test_detect_acoustic_knee_plateau_step(self) -> None:
        samples = self._make_clara_samples()
        knee = gps.detect_acoustic_knee(samples, gpu_idx=0)
        self.assertEqual(knee.method, "plateau_step")
        self.assertEqual(knee.t_knee_c, 66.0)
        self.assertEqual(knee.fan_floor_pct, 69.0)
        self.assertEqual(knee.fan_post_knee_pct, 74.0)
        self.assertEqual(knee.zero_rpm_max_temp_c, 44.0)

    def test_detect_acoustic_knee_piecewise_fallback(self) -> None:
        samples = []
        # Smooth ramp from 40% to 54% without a sharp >=2.5% step jump
        temps_fans = [(50, 40), (52, 41), (54, 42), (56, 43), (58, 44), (60, 46), (62, 48), (64, 50), (66, 52), (68, 54)]
        for i, (t, f) in enumerate(temps_fans):
            samples.append(gps.TelemetrySample("2026-12-24T00:00:00Z", float(i), "run", "cfg", 1, 1, float(t), 150.0, 95.0, float(f), 1700.0, 7500.0))
        knee = gps.detect_acoustic_knee(samples, gpu_idx=1)
        self.assertEqual(knee.method, "piecewise_linear")
        self.assertIsNotNone(knee.t_knee_c)

    def test_curve_fits_clara_data(self) -> None:
        # Linear region 280-320W
        lin = gps.fit_ols([280.0, 300.0, 320.0], [7187.5, 7398.5, 7601.5], "linear")
        self.assertIsNotNone(lin)
        assert lin is not None
        self.assertAlmostEqual(lin.slope, 10.35, delta=1.0)
        self.assertLess(lin.max_rel_err_pct, 0.2)

        # Logarithmic saturation 280-370W
        log_fit = gps.fit_ols([280.0, 300.0, 320.0, 370.0], [7187.5, 7398.5, 7601.5, 7902.5], "logarithmic")
        self.assertIsNotNone(log_fit)
        assert log_fit is not None
        self.assertGreater(log_fit.r_squared, 0.98)
        self.assertLess(log_fit.max_rel_err_pct, 0.7)

    def test_sweet_spot_selection_clara(self) -> None:
        gpus = [
            gps.GPUInfo(0, "NVIDIA GeForce RTX 3090", 320.0, 370.0, 100.0, 390.0),
            gps.GPUInfo(1, "NVIDIA GeForce RTX 3090", 300.0, 350.0, 100.0, 370.0),
        ]
        samples = self._make_clara_samples()
        # Add GPU 1 samples (knee at 66°C too)
        for t in range(55, 66):
            samples.append(gps.TelemetrySample("2026-12-24T00:01:00Z", float(t), "run", "320W/300W", 1, 1, float(t), 295.0, 95.0, 69.0, 1750.0, 9500.0))
        for t in (66, 67):
            samples.append(gps.TelemetrySample("2026-12-24T00:02:00Z", float(t), "run", "280W/300W", 1, 1, float(t), 295.0, 95.0, 74.0, 1750.0, 9500.0))

        runs = [
            gps.RunMetrics("280W/300W", {0: 280, 1: 300}, 1, 45000, 512, 6.26, 8.2, 7187.5, 260.0, "timings", "timings", {
                0: {"temp_max_c": 60.9, "temp_avg_c": 57.0, "fan_max_pct": 69.0, "power_avg_w": 275.0},
                1: {"temp_max_c": 66.5, "temp_avg_c": 62.0, "fan_max_pct": 72.0, "power_avg_w": 295.0},
            }),
            gps.RunMetrics("300W/300W", {0: 300, 1: 300}, 1, 45000, 512, 6.08, 8.0, 7398.5, 266.0, "timings", "timings", {
                0: {"temp_max_c": 60.9, "temp_avg_c": 57.5, "fan_max_pct": 69.0, "power_avg_w": 295.0},
                1: {"temp_max_c": 66.2, "temp_avg_c": 62.5, "fan_max_pct": 69.0, "power_avg_w": 295.0},
            }),
            gps.RunMetrics("320W/300W", {0: 320, 1: 300}, 1, 45000, 512, 5.92, 7.8, 7601.5, 270.0, "timings", "timings", {
                0: {"temp_max_c": 58.8, "temp_avg_c": 56.0, "fan_max_pct": 69.0, "power_avg_w": 315.0},
                1: {"temp_max_c": 63.6, "temp_avg_c": 60.0, "fan_max_pct": 69.0, "power_avg_w": 295.0},
            }),
            gps.RunMetrics("370W/350W", {0: 370, 1: 350}, 1, 45000, 512, 5.69, 7.5, 7902.5, 276.0, "timings", "timings", {
                0: {"temp_max_c": 66.1, "temp_avg_c": 62.0, "fan_max_pct": 74.0, "power_avg_w": 365.0},
                1: {"temp_max_c": 63.7, "temp_avg_c": 60.0, "fan_max_pct": 69.0, "power_avg_w": 340.0},
            }),
        ]

        analysis = gps.compute_analysis(gpus, runs, samples)
        winner = analysis["sweet_spot"]["config"]
        self.assertIsNotNone(winner)
        self.assertEqual(winner["config_id"], "320W/300W")
        self.assertTrue(winner["below_acoustic_knee"])
        self.assertIn("gpu0_pct_tdp_to_pct_prefill", analysis["curve_fits"])

    def test_parse_power_configs_pct_and_pairs(self) -> None:
        gpus = [
            gps.GPUInfo(0, "RTX 3060", 170.0, 170.0, 100.0, 240.0),
            gps.GPUInfo(1, "RTX 3060", 170.0, 170.0, 100.0, 180.0),
        ]
        cfgs = gps.parse_power_configs(gpus, None, None, "75,100", "90", None)
        self.assertEqual(cfgs, [{0: 128, 1: 153}, {0: 170, 1: 153}])

        pairs = gps.parse_power_configs(gpus, None, None, None, None, "170:170,150:140")
        self.assertEqual(pairs, [{0: 170, 1: 170}, {0: 150, 1: 140}])

    def test_prompt_cache_busting(self) -> None:
        p1 = gps.build_long_prefill_prompt(5000, "run-1")
        p2 = gps.build_long_prefill_prompt(5000, "run-2")
        self.assertEqual(len(p1), 5000)
        self.assertEqual(len(p2), 5000)
        self.assertNotEqual(p1[:40], p2[:40])


if __name__ == "__main__":
    unittest.main()
