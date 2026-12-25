# moe-fit

![moe-fit preset output: 8 GPUs fit, 4 GPUs do not](screenshot.png)

Check whether a mixture-of-experts (MoE) checkpoint fits your GPUs before you download it.

Every expert has to be in memory, even though each token uses only a few of them. Capacity is set by **total** parameters. The **active** count does not reduce the memory needed for weights.

Requires Python 3 (tested on 3.12). No dependencies, no installation: copy `moe_fit.py` and run it.

## Usage

```sh
python3 moe_fit.py --total-params-b 560 --active-params-b 25 --gpu-vram-gb 141 --gpu-count 4
```

```text
Weight size:                          560 GB
Weights + 10% overhead:               616 GB
KV cache:                             not included
Total required:                       616 GB
Minimum GPUs at 141 GB:               5
Active ratio:                         4.464%
Active weight read per token (rough): 25 GB
Per-GPU load on 4 GPUs:               154 GB
Verdict:                              DOES NOT FIT
```

| Option | Meaning |
| --- | --- |
| `--total-params-b` | Total parameters, in billions (required) |
| `--active-params-b` | Parameters active per token, in billions (required, at most total) |
| `--bytes-per-param` | Storage per parameter. Default 1 (FP8). Use 2 for BF16/FP16, 0.5 for 4-bit |
| `--gpu-vram-gb` | Memory per GPU in decimal GB (required) |
| `--gpu-count` | GPUs you have. Adds per-GPU load and the verdict |
| `--overhead-pct` | Headroom added on top of weights. Default 10 |
| `--context-tokens` | Total cached tokens across all concurrent sequences |
| `--kv-bytes-per-token` | KV cache bytes per token for the whole model (all layers, all GPUs) |
| `--format` | `text` (default), `json` or `markdown` |

`--context-tokens` and `--kv-bytes-per-token` must be given together.

### Exit status

| Code | Meaning |
| --- | --- |
| 0 | Fits, or no `--gpu-count` was given so there is no verdict |
| 1 | Does not fit |
| 2 | Invalid input |

To gate a download on the result, pass `--gpu-count` and chain with `&&`:

```sh
python3 moe_fit.py --total-params-b 560 --active-params-b 25 \
    --gpu-vram-gb 141 --gpu-count 8 && ./download.sh
```

`./download.sh` stands for your own download command.

### With KV cache

The KV figure below (100,000 bytes per token) is a made-up example, not a property of any model.

```sh
python3 moe_fit.py --total-params-b 560 --active-params-b 25 --gpu-vram-gb 141 \
    --gpu-count 8 --context-tokens 1000000 --kv-bytes-per-token 100000 --format markdown
```

```markdown
| Metric | Value |
| --- | --- |
| Weight size | 560 GB |
| Weights + 10% overhead | 616 GB |
| KV cache | 100 GB |
| Total required | 716 GB |
| Minimum GPUs at 141 GB | 6 |
| Active ratio | 4.464% |
| Active weight read per token (rough) | 25 GB |
| Per-GPU load on 8 GPUs | 89.5 GB |
| Verdict | FIT |
```

## Preset: ling-3.3-flash

```sh
python3 moe_fit.py preset ling-3.3-flash
```

```text
Preset: ling-3.3-flash
Preset facts: 560B total, 25B active, FP8 (1 byte/param), official recipe 8 x 141 GB GPUs. The overhead percentage is this tool's assumption.

Weight size:                          560 GB
Weights + 10% overhead:               616 GB
KV cache:                             not included
Total required:                       616 GB
Minimum GPUs at 141 GB:               5
Active ratio:                         4.464%
Active weight read per token (rough): 25 GB
Per-GPU load on 8 GPUs:               77 GB
Verdict:                              FIT

Maths:
  weights = 560e9 params x 1 byte/param / 1e9 = 560 GB
  with overhead = 560 x (1 + 10/100) = 616 GB
  minimum GPUs = ceil(616 / 141) = 5
  per GPU = 616 / 8 = 77 GB <= 141 GB
  active ratio = 25 / 560 = 4.464%
  active read per token = 25e9 x 1 / 1e9 = 25 GB
```

The preset contains these facts: 560B total parameters, 25B active, FP8 at 1 byte per parameter, and an official recipe of 8 GPUs with 141 GB each. The 10% overhead is this tool's default, not part of the recipe. Check the facts against the model's current release notes before relying on them.

The arithmetic minimum (5) is lower than the recipe's 8. It is a capacity floor, not a tested deployment: your serving engine may only support certain GPU counts, and it needs memory this calculation leaves out.

`--gpu-count`, `--overhead-pct`, `--format` and the two KV options also work with the preset.

## Formulas

```text
weights GB          = total_params_b x bytes_per_param
KV cache GB         = context_tokens x kv_bytes_per_token / 1e9
required GB         = weights x (1 + overhead_pct / 100) + KV cache
minimum GPUs        = ceil(required / gpu_vram_gb)
per-GPU load        = required / gpu_count
FIT                 = per-GPU load <= gpu_vram_gb
active ratio        = active / total x 100
active read per token GB = active_params_b x bytes_per_param
```

## Limits

- KV cache is excluded unless both KV options are given.
- Activations, communication buffers, the runtime itself and memory fragmentation are not modelled. The overhead percentage is a flat allowance on weights, not an estimate of any of them.
- Per-GPU load assumes a perfectly even split. Real sharding can be uneven, and some layers or experts may be replicated.
- One bytes-per-parameter value applies to the whole model. Mixed-precision checkpoints (for example, some layers kept in BF16) are larger than this predicts.
- Units are decimal (1 GB = 1e9 bytes). If your GPU size is quoted in GiB, multiply by 1.0737 first.
- Active read per token is a rough figure: active parameters times width. It ignores batching (different tokens pick different experts), caching and speculative decoding. It is not a speed prediction.
- FIT means the numbers above fit. It does not guarantee the model will load or run.
- Disk space and download size are not checked. The files may differ from the weight size shown.

## Tests

```sh
python3 -m unittest -v
```

## License

MIT, see [LICENSE](LICENSE).

Preset source: https://huggingface.co/inclusionAI/Ling-3.3-flash
