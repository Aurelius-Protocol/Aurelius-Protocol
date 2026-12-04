# Gamma funding

Gamma purchases burn Gamma from a deposit on SN37 and credit Work Tokens (WT) to your
registered miner. Use the public readiness check to see whether Central offers Gamma.
The miner supports deposit-hotkey spends on Finney runtime 498, transaction version 2.
Earlier runtime 497 intents remain observable with their original signed policy.
When Gamma is unavailable, use [native-alpha funding](../README.md#4-fund-evaluations).

## Check availability and your deposit

The availability check uses the public chain and Central. It does not load a wallet.

```sh
aurelius-miner fund --method gamma
```

A signed policy lists the eligible packs and service. To check a pack against a specific deposit,
set `GAMMA_HOTKEY` to its SS58 address and `PACK_ID` to a pack listed in the policy.

```sh
aurelius-miner fund --method gamma --gamma-hotkey "$GAMMA_HOTKEY" --pack "$PACK_ID"
```

Create or fund the deposit separately with the pinned `btcli gamma mint` command. Use a
dedicated Gamma deposit hotkey distinct from your mining hotkey, service hotkey and coldkey.
The same coldkey must own the Gamma deposit and the registered miner. The deposit's
balance and daily cap must cover the selected pack. The coldkey controls minting and caps.
Purchases can be signed with the deposit hotkey alone.

## Prepare and submit once

On your wallet machine, export the normal miner environment for the registered mining
hotkey. Set `FUNDING_WALLET` to the wallet name and `GAMMA_HOTKEY_NAME` to the alias of
the deposit hotkey in its `hotkeys` directory. The command verifies Central's signed
quote, signs one mortal transaction with the deposit hotkey and asks Central to bind
its hash before showing the preview. The transaction bytes stay local until you execute.

```sh
aurelius-miner fund --method gamma --prepare --intent-dir "$PWD/funding/gamma-001" \
  --pack "$PACK_ID" --gamma-hotkey "$GAMMA_HOTKEY" --hotkey-name "$GAMMA_HOTKEY_NAME" \
  --wallet-name "$FUNDING_WALLET" --wallet-path "$HOME/.bittensor/wallets"
```

Review the Gamma amount, service, WT and expiry. The reviewed spend has zero network fee
and zero tip. Submit once with the same journal. Execution needs no wallet.

```sh
aurelius-miner fund --method gamma --execute --intent-dir "$PWD/funding/gamma-001"
```

Observe from the original miner environment. Central confirms credit with a signed receipt
bound to the exact transaction and its canonical finalized block.

```sh
aurelius-miner fund --method gamma --status --intent-dir "$PWD/funding/gamma-001"
```

| Status | Meaning |
| --- | --- |
| `AWAITING_BINDING` | Signed locally. Rerun `--prepare` with the same journal to finish binding. |
| `PREPARED_NOT_SUBMITTED` | Bound by Central. An explicit `--execute` submits it. |
| `SUBMISSION_ATTEMPTED` | A submission was attempted. Use `--status` to observe it. |
| `OUTCOME_UNKNOWN` | Central has yet to confirm the outcome. Rerun `--status` later. |
| `EXPIRED` | Central reports that the payment era closed without settlement. |
| `CENTRAL_CREDITED` | A matching signed receipt was verified. |

Keep the journal through pending and completed purchases. A transport failure after the
attempt never triggers an automatic resubmission. The older runtime 490 implementation
remains available for retained journals and compatible historical runtimes.
The [Central contract](gamma-hotkey-protocol.md) describes the service and wire requirements.
