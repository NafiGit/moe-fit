import contextlib
import io
import json
import unittest

import moe_fit

BASE = ["--total-params-b", "560", "--active-params-b", "25", "--gpu-vram-gb", "141"]


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = moe_fit.main(argv)
        except SystemExit as exit_:
            code = exit_.code
    return code, out.getvalue(), err.getvalue()


class LingPresetTests(unittest.TestCase):
    def preset(self, *extra):
        code, out, _ = run(["preset", "ling-3.3-flash", "--format", "json", *extra])
        return code, json.loads(out)

    def test_recipe_maths(self):
        code, data = self.preset()
        self.assertEqual(code, 0)
        self.assertEqual(data["weights_gb"], 560)
        self.assertEqual(data["weights_with_overhead_gb"], 616)
        self.assertEqual(data["gpu_count"], 8)
        self.assertEqual(data["per_gpu_load_gb"], 77)
        self.assertEqual(data["min_gpus"], 5)
        self.assertAlmostEqual(data["active_ratio_pct"], 100 * 25 / 560)
        self.assertEqual(data["active_weight_read_per_token_gb"], 25)
        self.assertEqual(data["verdict"], "FIT")

    def test_four_gpus_do_not_fit(self):
        code, data = self.preset("--gpu-count", "4")
        self.assertEqual(code, 1)
        self.assertEqual(data["per_gpu_load_gb"], 154)
        self.assertEqual(data["verdict"], "DOES NOT FIT")

    def test_text_shows_maths(self):
        _, out, _ = run(["preset", "ling-3.3-flash"])
        self.assertIn("560 x (1 + 10/100) = 616 GB", out)
        self.assertIn("ceil(616 / 141) = 5", out)
        self.assertIn("616 / 8 = 77 GB <= 141 GB", out)


class CalculationTests(unittest.TestCase):
    def test_exact_boundary_fits(self):
        # In binary floating point 100 * 1.1 > 110, which would need 2 GPUs.
        report = moe_fit.calculate(100, 10, 1, 110, gpu_count=1)
        self.assertEqual(report["min_gpus"], 1)
        self.assertEqual(report["verdict"], "FIT")

    def test_kv_cache_can_change_verdict(self):
        report = moe_fit.calculate(560, 25, 1, 141, gpu_count=5,
                                   context_tokens=1_000_000,
                                   kv_bytes_per_token=100_000)
        self.assertEqual(report["kv_cache_gb"], 100)
        self.assertEqual(report["required_gb"], 716)
        self.assertEqual(report["verdict"], "DOES NOT FIT")

    def test_bytes_per_param_scales_sizes(self):
        report = moe_fit.calculate(560, 25, 2, 141, overhead_pct=0)
        self.assertEqual(report["required_gb"], 1120)
        self.assertEqual(report["active_weight_read_per_token_gb"], 50)

    def test_no_gpu_count_means_no_verdict(self):
        code, out, _ = run(BASE)
        self.assertEqual(code, 0)
        self.assertNotIn("Verdict", out)
        self.assertIn("not included", out)

    def test_library_rejects_bad_values(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                moe_fit.calculate(bad, 1, 1, 80)


class CliTests(unittest.TestCase):
    def assert_rejected(self, argv, message):
        code, out, err = run(argv)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(message, err)

    def test_active_above_total(self):
        self.assert_rejected(
            ["--total-params-b", "10", "--active-params-b", "11", "--gpu-vram-gb", "80"],
            "cannot exceed")

    def test_active_equal_to_total_is_allowed(self):
        code, _, _ = run(
            ["--total-params-b", "10", "--active-params-b", "10", "--gpu-vram-gb", "80"])
        self.assertEqual(code, 0)

    def test_bad_numbers(self):
        for flag, value in (("--gpu-vram-gb", "0"), ("--gpu-vram-gb", "-5"),
                            ("--total-params-b", "nan"), ("--total-params-b", "560B"),
                            ("--bytes-per-param", "1e999999999"),
                            ("--gpu-count", "2.5"), ("--gpu-count", "0"),
                            ("--overhead-pct", "-1"), ("--context-tokens", "0")):
            with self.subTest(flag=flag, value=value):
                self.assert_rejected([*BASE, flag, value], flag)

    def test_kv_arguments_must_be_paired(self):
        self.assert_rejected([*BASE, "--context-tokens", "1000"], "together")
        self.assert_rejected([*BASE, "--kv-bytes-per-token", "1000"], "together")

    def test_markdown_output(self):
        code, out, _ = run([*BASE, "--gpu-count", "8", "--format", "markdown"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("| Metric | Value |"))
        self.assertIn("| Verdict | FIT |", out)


if __name__ == "__main__":
    unittest.main()
