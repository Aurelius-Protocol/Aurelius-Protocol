# Incentive mechanism

Miners pay work-tokens (WT) for evaluation. Scientific results determine who holds a lane's
title. The lane budget, reward decay and payout multiplier determine how much of that budget
the title holder can earn. Stake and WT do not improve a scientific score.

> **Open beta.** These rules and parameters can change. Use the signed
> [public configuration](https://central.aureliusaligned.ai/api/config) for current values.
> The purpose is to reward useful work by miners who maintain genuine subnet stake.
> Exploiting implementation gaps, staking briefly around valuations, borrowing stake or
> counting the same stake twice is out of bounds. We audit rewards against chain data and
> may adjust them retroactively. The miner asks for agreement before `serve` or `fund` and
> again when the terms change.

## Lane budgets

The following settings were verified against signed config v70 on **2026-12-02**.

| Lane | Maximum reservation as a share of subnet emissions | Reward eligibility |
| --- | --- | --- |
| [Qwen2.5 Layer-19 SAEBench](lanes/qwen25.md) | 20% | Eligible crown, reward decay and Qwen capital rules |
| [Legacy OLMo](lanes/lane1.md) | 10% during the transition | Eligible champion with a fresh result or applicable grace, under current-stake rules |

The reward pool is 30% of subnet emissions, with 70% base burn. Unused or withheld shares
burn, including the part withheld by a payout multiplier. The two reservations do not
rebalance into each other. Published weights and realized on-chain emissions are separate.

Qwen activated at finalized block **9,618,889**. Under the current 14-day policy, the OLMo
transition ends on **December 14, 2026 at 09:25:36 UTC**. At that point OLMo stops taking
new paid submissions and its reservation goes to burn.

## Qwen crown and decay

The [Qwen guide](lanes/qwen25.md) describes the evaluation, reference and title comparison.
An eligible crown starts a decay clock. The current decay factor is
`1 - (min(d, D) / D)^4`, where `d` is the number of completed days since confirmation and
`D` is 14 days. At zero, the title can still be challenged. A qualifying new crown after
30 days at zero revives the lane with a 30-day decay period. Re-evaluating or repacking the
same artifact does not restart the clock. The OLMo renewal helper does not apply to Qwen.

## Stake multipliers

Only finalized chain evidence counts. The subnet values current stake every 10 blocks.
Only miner-owned alpha counts for the current-stake factor. Delegated alpha, TAO and WT do
not count. The calculation groups stake by coldkey and distributes it across its eligible
registered hotkeys in proportion to eligible owned stake.

**Qwen.** The payout factor is the sum of the owner-conviction factor and a capped
ordinary-stake contribution, capped overall at 1. The current rules are:

```text
K = eligible perpetual owner-hotkey lock credit in alpha
S = ordinary owned stake in alpha
owner_conviction = K / (K + 20,000/9) when eligible, otherwise 0
ordinary_stake   = 0.30 * S / (S + 50,000/19)
payout_factor    = min(1, owner_conviction + ordinary_stake)
earned_share     = 0.20 * decay_factor * payout_factor
```

An eligible conviction credit of 20,000 alpha gives a 90% conviction factor before the
ordinary-stake contribution. Only perpetual locks on the subnet owner hotkey named in
signed config count toward conviction. Transferred-in lock mass does not earn credit.
The signed policy requires mining emissions to be re-locked within 14,400 blocks
(about 48 hours). An overdue re-lock suspends conviction eligibility until cured. An
early exit can trigger a ban under the signed exit rules. Unavailable stake or conviction
evidence can withhold the lane's payout for that valuation.

**Legacy OLMo.** The transition retains the current-stake multiplier
`S / (S + 10,000/19)`. It reaches 95% at 10,000 owned alpha. Eligibility also requires
a fresh paid result. Normal freshness is 3,600 blocks (about 12 hours), with a conditional
and bounded 48-hour payout grace. A title can persist beyond payout eligibility.
The [optional OLMo renewal helper](README.md#optional-olmo-winner-renewal) reserves an
explicit WT budget. Stop it before the transition ends.

## Work-tokens

- WT are prepaid evaluation credits for your `(coldkey, hotkey, netuid)`. The current
  native-alpha purchase rate is **1 WT per alpha**, with exact fractional carry for the
  same beneficiary. Use `aurelius-miner fund` to verify the destination and terms before
  sending. Credit is confirmed by a verified receipt after finalization. Spending alpha
  on WT reduces the stake available for payout.
- Both current SAE competitions charge **10 WT** per admitted evaluation. The Qwen tariff
  is `managed-sae-full-10wt-v1`, cost model v3, `gpu_sae_fullbench`. The legacy OLMo
  tariff uses cost model v2, `gpu_sae_verdict`. Qwen's challenger and incumbent
  comparisons and external judging are covered by the Qwen evaluation tariff.
- The ledger charges a logical candidate once per fanout window. A different candidate
  or a submission in a later window can trigger a new charge. Scientific losses still
  spend WT. Infrastructure failures may be refunded. The ledger records the actual refund.
- Gamma purchases require an active signed purchase policy and a registered on-chain
  Aurelius service. Check availability and pack prices with `aurelius-miner fund --method gamma`.
  See [Gamma funding](docs/gamma-funding.md) for the current workflow.

```sh
aurelius-miner economics --netuid 37
aurelius-sae status --accounting --netuid 37
```

The economics command reads your WT balance, signed published price policy and recent
receipts, and displays the installed tariffs for active managed lanes.
The Qwen tariff is also shown in `aurelius-sae preview --lane qwen25_saebench_l19_v1`.
Evaluate operating and training costs before committing funds.

[Lane guides](lanes/README.md) · [Miner setup](README.md)
