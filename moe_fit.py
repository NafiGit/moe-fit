#!/usr/bin/env python3
"""moe-fit: check whether an MoE checkpoint fits your GPUs before downloading it.

All sizes are decimal: 1 GB = 1e9 bytes. Parameter counts are in billions, so
params_b * bytes_per_param is already a size in GB.
"""

import argparse
import json
import math
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__version__ = "0.1.0"

EXIT_OK = 0
EXIT_DOES_NOT_FIT = 1
# argparse exits with 2 on invalid input.

PRESETS = {
    "ling-3.3-flash": {
        "total_params_b": Fraction(560),
        "active_params_b": Fraction(25),
        "bytes_per_param": Fraction(1),  # FP8
        "gpu_vram_gb": Fraction(141),
        "gpu_count": 8,  # official recipe: 8 x 141 GB
    },
}

# Bounds keep exact arithmetic cheap (1e999999999 would otherwise hang).
_SMALLEST = Decimal("1e-18")
_LARGEST = Decimal("1e18")


def _number(text, allow_zero=False):
    """Parse a decimal string into an exact Fraction."""
    rule = "zero or a positive number" if allow_zero else "a positive number"
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"must be {rule}, got {text!r}") from None
    if value.is_finite():
        if allow_zero and value == 0:
            return Fraction(0)
        if _SMALLEST <= value <= _LARGEST:
            return Fraction(value)
        if value > 0:
            raise argparse.ArgumentTypeError(
                f"must be between 1e-18 and 1e18, got {text!r}"
            )
    raise argparse.ArgumentTypeError(f"must be {rule}, got {text!r}")


def positive_number(text):
    return _number(text)


def non_negative_number(text):
    return _number(text, allow_zero=True)


def positive_int(text):
    try:
        value = _number(text)
    except argparse.ArgumentTypeError:
        value = None
    if value is None or value.denominator != 1:
        raise argparse.ArgumentTypeError(f"must be a positive whole number, got {text!r}")
    return int(value)


def calculate(total_params_b, active_params_b, bytes_per_param, gpu_vram_gb,
              gpu_count=None, overhead_pct=10, context_tokens=None,
              kv_bytes_per_token=None):
    """Return the fit report as a dict of exact values.

    required = weights * (1 + overhead_pct / 100) + KV cache
    The overhead percentage applies to weights only. KV cache is counted only
    when both context_tokens and kv_bytes_per_token are given.
    """
    required_positive = {
        "total_params_b": total_params_b,
        "active_params_b": active_params_b,
        "bytes_per_param": bytes_per_param,
        "gpu_vram_gb": gpu_vram_gb,
    }
    optional_positive = {
        "gpu_count": gpu_count,
        "context_tokens": context_tokens,
        "kv_bytes_per_token": kv_bytes_per_token,
    }
    for name, value in {**required_positive, **optional_positive}.items():
        if value is None and name in optional_positive:
            continue
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive number, got {value}")
    if not math.isfinite(overhead_pct) or overhead_pct < 0:
        raise ValueError(f"overhead_pct must be zero or positive, got {overhead_pct}")
    if active_params_b > total_params_b:
        raise ValueError(
            f"active params ({float(active_params_b):g}B) cannot exceed "
            f"total params ({float(total_params_b):g}B)"
        )
    if (context_tokens is None) != (kv_bytes_per_token is None):
        raise ValueError("context tokens and KV bytes per token must be given together")

    total = Fraction(total_params_b)
    active = Fraction(active_params_b)
    width = Fraction(bytes_per_param)
    vram = Fraction(gpu_vram_gb)

    weights_gb = total * width
    with_overhead_gb = weights_gb * (1 + Fraction(overhead_pct) / 100)
    kv_gb = None
    if context_tokens is not None:
        kv_gb = Fraction(context_tokens) * Fraction(kv_bytes_per_token) / 10**9
    required_gb = with_overhead_gb + (kv_gb or 0)

    report = {
        "total_params_b": total,
        "active_params_b": active,
        "bytes_per_param": width,
        "gpu_vram_gb": vram,
        "overhead_pct": Fraction(overhead_pct),
        "weights_gb": weights_gb,
        "weights_with_overhead_gb": with_overhead_gb,
        "kv_cache_gb": kv_gb,
        "required_gb": required_gb,
        "min_gpus": math.ceil(required_gb / vram),
        "active_ratio_pct": active / total * 100,
        "active_weight_read_per_token_gb": active * width,
        "gpu_count": gpu_count,
        "per_gpu_load_gb": None,
        "verdict": None,
    }
    if gpu_count is not None:
        per_gpu = required_gb / gpu_count
        report["per_gpu_load_gb"] = per_gpu
        report["verdict"] = "FIT" if per_gpu <= vram else "DOES NOT FIT"
    return report


def _fmt(value):
    """Up to 3 decimals, without trailing zeros."""
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    if text == "0" and value:
        return f"{float(value):.3g}"
    return text


def maths_lines(r):
    """Show how each number in the report was derived."""
    lines = [
        f"weights = {_fmt(r['total_params_b'])}e9 params x "
        f"{_fmt(r['bytes_per_param'])} byte/param / 1e9 = {_fmt(r['weights_gb'])} GB",
        f"with overhead = {_fmt(r['weights_gb'])} x (1 + {_fmt(r['overhead_pct'])}/100) "
        f"= {_fmt(r['weights_with_overhead_gb'])} GB",
    ]
    if r["kv_cache_gb"] is not None:
        lines.append(
            f"required = {_fmt(r['weights_with_overhead_gb'])} + "
            f"{_fmt(r['kv_cache_gb'])} KV = {_fmt(r['required_gb'])} GB"
        )
    lines.append(
        f"minimum GPUs = ceil({_fmt(r['required_gb'])} / {_fmt(r['gpu_vram_gb'])}) "
        f"= {r['min_gpus']}"
    )
    if r["gpu_count"] is not None:
        sign = "<=" if r["verdict"] == "FIT" else ">"
        lines.append(
            f"per GPU = {_fmt(r['required_gb'])} / {r['gpu_count']} = "
            f"{_fmt(r['per_gpu_load_gb'])} GB {sign} {_fmt(r['gpu_vram_gb'])} GB"
        )
    lines.append(
        f"active ratio = {_fmt(r['active_params_b'])} / {_fmt(r['total_params_b'])} "
        f"= {_fmt(r['active_ratio_pct'])}%"
    )
    lines.append(
        f"active read per token = {_fmt(r['active_params_b'])}e9 x "
        f"{_fmt(r['bytes_per_param'])} / 1e9 = "
        f"{_fmt(r['active_weight_read_per_token_gb'])} GB"
    )
    return lines


def _rows(r):
    kv = "not included" if r["kv_cache_gb"] is None else f"{_fmt(r['kv_cache_gb'])} GB"
    rows = [
        ("Weight size", f"{_fmt(r['weights_gb'])} GB"),
        (f"Weights + {_fmt(r['overhead_pct'])}% overhead",
         f"{_fmt(r['weights_with_overhead_gb'])} GB"),
        ("KV cache", kv),
        ("Total required", f"{_fmt(r['required_gb'])} GB"),
        (f"Minimum GPUs at {_fmt(r['gpu_vram_gb'])} GB", str(r["min_gpus"])),
        ("Active ratio", f"{_fmt(r['active_ratio_pct'])}%"),
        ("Active weight read per token (rough)",
         f"{_fmt(r['active_weight_read_per_token_gb'])} GB"),
    ]
    if r["gpu_count"] is not None:
        rows.append((f"Per-GPU load on {r['gpu_count']} GPUs",
                     f"{_fmt(r['per_gpu_load_gb'])} GB"))
        rows.append(("Verdict", r["verdict"]))
    return rows


def _json_value(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else float(value)
    return value


def render(report, fmt="text", preset=None):
    """Format a report. A preset name adds the derivation and its source note."""
    note = None
    if preset:
        recipe = PRESETS[preset]
        note = (
            f"Preset facts: {_fmt(recipe['total_params_b'])}B total, "
            f"{_fmt(recipe['active_params_b'])}B active, FP8 (1 byte/param), "
            f"official recipe {recipe['gpu_count']} x "
            f"{_fmt(recipe['gpu_vram_gb'])} GB GPUs. "
            "The overhead percentage is this tool's assumption."
        )

    if fmt == "json":
        data = {key: _json_value(value) for key, value in report.items()}
        if preset:
            data.update(preset=preset, note=note, maths=maths_lines(report))
        return json.dumps(data, indent=2)

    if fmt == "markdown":
        lines = [f"## {preset}", "", note, ""] if preset else []
        lines += ["| Metric | Value |", "| --- | --- |"]
        lines += [f"| {label} | {value} |" for label, value in _rows(report)]
        if preset:
            lines += ["", "### Maths", ""]
            lines += [f"- `{line}`" for line in maths_lines(report)]
        return "\n".join(lines)

    lines = [f"Preset: {preset}", note, ""] if preset else []
    rows = _rows(report)
    pad = max(len(label) for label, _ in rows) + 1
    lines += [f"{label + ':':<{pad}} {value}" for label, value in rows]
    if preset:
        lines += ["", "Maths:"]
        lines += [f"  {line}" for line in maths_lines(report)]
    return "\n".join(lines)


def _add_common_options(parser):
    parser.add_argument("--overhead-pct", type=non_negative_number, default=Fraction(10),
                        metavar="PCT", help="headroom on top of weights (default: 10)")
    parser.add_argument("--context-tokens", type=positive_int, metavar="N",
                        help="total cached tokens across all concurrent sequences")
    parser.add_argument("--kv-bytes-per-token", type=positive_number, metavar="BYTES",
                        help="KV cache bytes per token for the whole model")
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    parser.add_argument("--version", action="version", version=f"moe-fit {__version__}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="moe_fit.py",
        allow_abbrev=False,
        description="Check whether an MoE checkpoint fits your GPUs before downloading it.",
        epilog="Presets: moe_fit.py preset NAME (see moe_fit.py preset --help). "
               "Exit status: 0 fits or no verdict, 1 does not fit, 2 invalid input.",
    )
    parser.add_argument("--total-params-b", type=positive_number, required=True,
                        metavar="B", help="total parameters, in billions")
    parser.add_argument("--active-params-b", type=positive_number, required=True,
                        metavar="B", help="parameters active per token, in billions")
    parser.add_argument("--bytes-per-param", type=positive_number, default=Fraction(1),
                        metavar="BYTES", help="default: 1 (FP8)")
    parser.add_argument("--gpu-vram-gb", type=positive_number, required=True,
                        metavar="GB", help="memory per GPU, decimal GB")
    parser.add_argument("--gpu-count", type=positive_int, metavar="N",
                        help="GPUs you have; adds per-GPU load and a verdict")
    _add_common_options(parser)
    return parser


def build_preset_parser():
    parser = argparse.ArgumentParser(
        prog="moe_fit.py preset",
        allow_abbrev=False,
        description="Run a built-in model preset and show the maths.",
    )
    parser.add_argument("name", choices=sorted(PRESETS))
    parser.add_argument("--gpu-count", type=positive_int, metavar="N",
                        help="try a different GPU count (default: the recipe's)")
    _add_common_options(parser)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    preset = None
    if argv[:1] == ["preset"]:
        parser = build_preset_parser()
        args = parser.parse_args(argv[1:])
        preset = args.name
        inputs = dict(PRESETS[preset])
        if args.gpu_count is not None:
            inputs["gpu_count"] = args.gpu_count
    else:
        parser = build_parser()
        args = parser.parse_args(argv)
        inputs = {key: getattr(args, key) for key in (
            "total_params_b", "active_params_b", "bytes_per_param",
            "gpu_vram_gb", "gpu_count")}

    try:
        report = calculate(overhead_pct=args.overhead_pct,
                           context_tokens=args.context_tokens,
                           kv_bytes_per_token=args.kv_bytes_per_token,
                           **inputs)
        output = render(report, args.format, preset)
    except ValueError as error:
        parser.error(str(error))
    except OverflowError:
        parser.error("result is too large to display; check the input units")

    print(output)
    return EXIT_DOES_NOT_FIT if report["verdict"] == "DOES NOT FIT" else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
