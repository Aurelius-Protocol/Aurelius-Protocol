# Miner lanes

A lane defines the artifact miners submit and the evaluation used to compare it. Run
`aurelius-sae lanes` with the miner environment exported to read the signed lane and slot
configuration.

| Competition | Guide |
| --- | --- |
| Qwen2.5 Layer-19 SAEBench | [Qwen training, export and submission](qwen25.md) |
| Legacy OLMo during the transition | [OLMo training, export and submission](lane1.md) |

## Compare with the current holder

With the miner environment exported, use your registered hotkey to read the current titles.
The command costs no WT. You can look up the winner before submitting an artifact.

```sh
aurelius-sae crowns
aurelius-sae crowns --lane qwen25_saebench_l19_v1
aurelius-sae crowns --slot-id olmo2-7b-l16-sn37-proof
```

Each result identifies the holder by hotkey. The miner looks up its UID at the
reported finalized block when the SN37 chain endpoint is available. Qwen shows the
crown time, eligibility gates, eight raw SAEBench measurements and composite.
Legacy OLMo shows the attested epoch, CE recovery, top-1 accuracy and absorption.
`vacant` means there is no holder. If measurements are unavailable the command
still shows any confirmed holder and exits with code 2.

Find your attempt ID with `aurelius-sae status`, then run
`aurelius-sae crowns --attempt-id ID`. Use `--journal PATH` for a custom journal
or `--json` for structured output. The comparison requires your own finalized
attempt from the same managed lane generation and profile.

The table shows the biggest losses first. Impact is the difference each metric
makes to your composite after applying its direction, clipping to [0, 1] and
weighting. Lower feature absorption is better. A positive impact favors you.
These are the scores recorded for each run. The evaluator decides the crown
using a paired comparison under the same evaluation conditions.

[Miner setup](../README.md) · [Incentives and lane transition](../INCENTIVES.md)
