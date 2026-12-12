# Qwen2.5 Layer-19 SAE competition

Use `qwen25_saebench_l19_v1` with `--lane`. The miner resolves the current task type, ingress
profile and lane status from the [signed subnet 37 configuration](https://central.aureliusaligned.ai/api/config).
Run `aurelius-sae lanes` with the miner environment exported to see the current selection. The
[legacy OLMo guide](lane1.md) covers its separate format and submission schedule.

## Train and export

| Parameter | Qwen2.5 evaluator requirement |
| --- | --- |
| Model | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) at `a09a35458c702b33eeacc393d103063234e8bc28` |
| Activation site | Output residual of `model.layers[19]`, zero-based |
| Model precision | BF16 |
| SAE dimensions | `d_in = 3584`, `d_sae = 131072` |
| SAE inference | Bias-centered BatchTopK with a stored per-token threshold |
| Benchmark | SAEBench 0.6.0, profile `saebench_qwen25_l19_full_v1` |
| Bundle limit | 4 GiB at ingress, including 16 framing bytes |

Train the SAE on activations from the pinned checkpoint and layer. During inference, subtract
`b_dec` from the residual before applying the encoder and its bias. Keep a preactivation only
when it is strictly greater than the stored threshold. Decode those activations and add
`b_dec`. Calibrate and save the threshold from training. The scalar `k` records the BatchTopK
training setting and must be in `[1, 131072]`. The evaluator applies the stored threshold at
inference time.

The bundle contains exactly two regular files. Generate `cfg.json` with the command below and
export `sae_weights.safetensors` with these exact tensor names, shapes and dtypes. A regular
SAE-Lens export needs conversion to these names, orientations and inference semantics.

| Tensor | Shape | Safetensors dtype |
| --- | --- | --- |
| `encoder.weight` | `[131072, 3584]` | F32 |
| `encoder.bias` | `[131072]` | F32 |
| `decoder.weight` | `[3584, 131072]` | F32 |
| `b_dec` | `[3584]` | F32 |
| `threshold` | scalar `[]`, nonnegative | F32 |
| `k` | scalar `[]` | I32 |

Keep training code, optimizer state and logs outside the bundle. The standard miner tools run
without SAE-Lens, TransformerLens, PyTorch or GPU access. Use [Qwen's pinned model files](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)
with your training environment and export finite FP32 weights.

## Local eligibility preflight

`aurelius-sae check` runs the fast bundle check by default. Add `--eligibility` to check
the bundle and measure its reconstruction, sparsity and anti-collapse gates on a public
sample. The preflight runs on your machine and needs no wallet, upload, staging, validator
request or Work Tokens. It uses the same signed lane configuration as the fast check. For a
fully offline run, set `AURELIUS_CONFIG_SNAPSHOT` to a current, locally saved signed snapshot.

Install the optional dependencies into the miner checkout. Use a Linux CUDA GPU with native
BF16 support and a driver compatible with your PyTorch build. Allow about 20 GB of disk for the
model cache plus the checkpoint, and plan for at least 24 GB of available GPU memory. Run time
depends on the GPU. The preflight runs three forward passes per batch to measure baseline,
SAE-reconstructed and zero-ablated cross-entropy.

```sh
uv sync --all-packages --extra bt --extra sae-preflight --no-dev --frozen --python 3.12
export CENTRAL_API_URL=https://central.aureliusaligned.ai

# Explicitly fetch the pinned public Qwen model and sample on the first run.
uv run --no-sync aurelius-sae check --lane qwen25_saebench_l19_v1 \
  --bundle ./my-sae --eligibility --download-assets

uv run --no-sync aurelius-sae check --lane qwen25_saebench_l19_v1 \
  --bundle ./my-sae --eligibility
```

The default cache is `~/.cache/aurelius/sae-preflight`. Use `--assets-dir` to choose a different
location. The profile verifies the public model files and sample sources by SHA-256. The model
and sample are read from the cache unless `--download-assets` is supplied. Let the check finish
reading the exported bundle before replacing or updating it.

The [versioned preflight profile](../subnet/src/subnet/lanes/interp_sae/qwen_preflight_v1.json)
pins `gutenberg-mixed-v1`. It takes an 8,192-token excerpt from each of 16 Project Gutenberg
plain-text editions spanning fiction, technical writing, philosophy, history and cookery, with
English, French and Spanish texts. The manifest records each ebook ID, the exact downloaded bytes
by hash and length, excerpt offset, and the final token fingerprint. The tool strips the Gutenberg
envelope, encodes with the pinned Qwen tokenizer without adding special tokens, and packs 131,072
tokens into 128-token contexts. A release-time comparison against the deployed paid eligibility
draw found zero shared contiguous spans of 64 tokens for this sample version.

Special BOS, padding and EOS IDs are excluded from interventions and feature counts. The SAE
uses FP32 bias-centered inference and its saved `threshold`. The report gives the number of
sampled and intervened tokens. Loss recovery is `(zero CE - reconstructed CE) / (zero CE - baseline CE)`.
Mean L0 is the number of active features per intervened token, and dead-feature fraction is the
fraction of features that never activated on those tokens.

The signed lane policy revision and profile identify the cutoffs used. Margins are in the same
units as each metric. Zero is on the inclusive cutoff, positive clears it, and negative misses it.
Exit code `0` means all public cutoffs were met, `1` means at least one was missed, and `2` means
the bundle or estimate was unavailable. If the lane or its revision has no installed preflight
profile, the command reports that explicitly.

The public-sample estimate is **uncalibrated**. Rarely used features can look dead on a shorter
sample, especially when its topics differ from the paid draw. There are too few paired retained
measurements around the boundaries to assign a likelihood of passing. The sealed evaluator
decides paid eligibility.

## Check, upload and stage

Complete the [miner setup](../README.md) first and keep `aurelius-miner serve` running. Use a
second shell with the same miner environment and set your own bundle directory and hotkey.

```sh
export LANE=qwen25_saebench_l19_v1
export BUNDLE=/absolute/path/to/qwen-bundle
export HOTKEY_SS58=YOUR_REGISTERED_HOTKEY_SS58

aurelius-sae lanes
aurelius-sae artifact-config --lane "$LANE" > "$BUNDLE/cfg.json"
aurelius-sae check --lane "$LANE" --bundle "$BUNDLE"
aurelius-miner balance --lane "$LANE"
```

`check` validates the bundle, model metadata, tensor layout, floating-point values and scalar
settings on CPU, then prints the digest and committed size. It scans the full checkpoint. A
compatible check does not measure competition scores. Confirm `can_afford(...)=True` before
planning a paid attempt. To verify funding from the real WT ledger, run
`aurelius-miner economics --netuid "$NETUID"` and check `account.balance.available_real >= 10`.

```sh
aurelius-sae-upload --lane "$LANE" --bundle "$BUNDLE" \
  --url https://artifacts.aureliusaligned.ai --wallet "$AURELIUS_BT_WALLET" \
  --journal "$AURELIUS_MINER_JOURNAL" --progress
```

Save the returned `ref` as `ARTIFACT_REF` and keep the checked bundle unchanged. The reference
must belong to your hotkey and match the exact bundle digest.

```sh
aurelius-sae preview --lane "$LANE"
aurelius-sae prepare --lane "$LANE" --bundle "$BUNDLE" \
  --artifact-ref "$ARTIFACT_REF" --hotkey "$HOTKEY_SS58" --stage > prepared.json
aurelius-miner validate
aurelius-miner pool list
```

Both commands read the finalized mainnet head via `SUBSTRATE_URL`. By default they select the
next full fanout window. Preparation reads the head after checking the bundle, so it may select
a later window than preview. Read the exact `fanout_window` and `attempt_id` from `prepared.json`.
To target a specific live or future window, pass `--fanout-window` explicitly. Qwen uses the
chain fanout window directly, with a width of 100 blocks in config v70. The standalone
`aurelius-sae-stage --lane` command takes the same bundle, hotkey and reference and stages
immediately for its selected window.

If you retry staging while a window is still live or upcoming, pass the original
`--fanout-window` so the retry addresses the same attempt.

```sh
aurelius-miner ready --lane "$LANE" --fanout-window "$WINDOW_ID"
aurelius-sae status --accounting --netuid "$NETUID" --attempt-id "$ATTEMPT_ID"
```

Leave the miner reachable through the full window. Run `ready` with the same wallet environment
and `AURELIUS_MINER_DATA` as `serve`. It checks that the staged artifact belongs to the serving
hotkey and prints the pool path. By default it checks the current finalized window and reports
whether your target is open, upcoming, or expired. An expired window returns
`fanout_window_expired`. The `--local-only` option reports `window_status: unchecked` for a
local staging check. When selection fails, the JSON reports the reason and includes an example
for each kind of skipped item, such as a different window, a disabled row, or an
invalid artifact reference. Use `aurelius-miner pool list` to inspect the reported item IDs.
A validator must pull your candidate and Central must admit the charge before evaluation starts.
The journal links your upload, staging, signed response and charge/refund observations to the
attempt. The public OLMo epoch verdict endpoint has no Qwen results. A charge confirms paid
admission and does not establish a crown. A staged window that expires without a charge must
be staged again explicitly for a later window.

## Read the exact attempt

Use `aurelius-sae crowns --lane qwen25_saebench_l19_v1` to see the current winner.
With a completed result, run `aurelius-sae crowns --attempt-id ID` for a
[side-by-side comparison](README.md#compare-with-the-current-holder).

`status --accounting` puts managed-lane feedback in `accounting.managed_attempts`.
Check `status` for the last verified stage and its timestamp. A paid attempt can be
queued, running, awaiting a verdict, finalized, or stopped by an infrastructure
failure. If an older evaluator record has no event timestamp, `observed_at` shows
when the stage was last verified. The command reports the charge and any observed refund separately.
It omits an ETA when the evaluator has no reliable estimate.

The eligibility section shows reconstruction, sparsity, and anti-collapse.
Mean L0 is the average number of active features per token. The threshold comes
from the evidence for the admitted benchmark profile. The benchmark lists each
configured component and its execution status. The composite appears only with
a verified complete comparison. The separate validator result carries the
validator's verdict score.

An illustrative completed comparison reports all eight components.

```json
{
  "status": {"state": "finalized", "stage": "validator_verdict", "updated_at": "2026-12-04T13:56:08.451901Z"},
  "work_tokens": {"charge": {"amount": 10}, "refund": {"status": "not_observed"}},
  "validator_result": {"verdict": "pass", "score": "0.0"},
  "saebench": {
    "status": "complete",
    "components": [
      {"name": "core_reconstruction", "status": "complete", "value": "0.62"},
      {"name": "sparse_probing", "status": "complete", "value": "0.62"},
      {"name": "feature_absorption", "status": "complete", "value": "0.38"},
      {"name": "scr", "status": "complete", "value": "0.62"},
      {"name": "tpp", "status": "complete", "value": "0.62"},
      {"name": "unlearning", "status": "complete", "value": "0.62"},
      {"name": "ravel", "status": "complete", "value": "0.62"},
      {"name": "autointerp", "status": "complete", "value": "0.62"}
    ],
    "composite": "0.620",
    "comparison": "incumbent_retained"
  }
}
```

This anonymized Qwen result shows a failed sparsity gate.

```json
{
  "status": {"state": "finalized", "stage": "validator_verdict", "updated_at": "2026-12-04T13:56:08.451901Z"},
  "work_tokens": {"charge": {"amount": 10}, "refund": {"status": "not_observed"}},
  "validator_result": {"verdict": "fail", "score": "0.0"},
  "eligibility": {
    "reconstruction": {"status": "passed"},
    "sparsity": {
      "status": "failed",
      "metric": "mean_l0",
      "unit": "active_features_per_token",
      "value": "1066.322495726496",
      "threshold": {"minimum": "40", "maximum": "958.6038876678876"}
    },
    "anti_collapse": {"status": "passed"}
  },
  "saebench": {
    "status": "partial",
    "components": [{"name": "autointerp", "status": "skipped"}]
  }
}
```

The failed-gate attempt ran seven native measurements. The suite stopped before
automated interpretability, and the response omitted the composite.

## How Qwen is scored

The paid evaluation measures eight equally weighted components. They are core reconstruction,
sparse probing, feature absorption, automatic interpretability, RAVEL, unlearning, sparse
concept removal (SCR) and targeted probe perturbation (TPP). Lower raw absorption is better.
The evaluator orients each component, clips it to `[0, 1]` and computes the weighted mean.

The current profile also requires cross-entropy loss recovered of at least `0.36`, mean L0
between `40` and `958.6038876678876`, and a dead-feature fraction of at most `0.5`. A vacant
title requires a qualifying composite at or above the reference score `0.44601285026325`.
Thereafter a challenger must strictly beat the incumbent under the same comparison context
and meet the gates. Repeat or repacked inference-equivalent artifacts do not create a new
crown or restart reward decay.

See the [incentives and payout rules](../INCENTIVES.md) for evaluation charges, crown decay
and the Qwen stake multiplier.
