# Aurelius Protocol — subnet 37 miner

Aurelius is Bittensor subnet **37**. Miners build tools that help explain and work with language
models, submit them for evaluation, and compete for rewards. The current SAE competitions are
Qwen2.5 Layer-19 SAEBench and the legacy OLMo lane during its transition.

This repository contains the miner, the SAE submission tools and the shared protocol they need.

- Read the [incentives](INCENTIVES.md) before starting. Each lane has its own scoring and
  payout rules.
- Start with the [Qwen2.5 guide](lanes/qwen25.md) for a new submission. The
  [legacy OLMo guide](lanes/lane1.md) applies during the transition.

## What you need

- Linux with Git, curl, Bash, Python **3.11 or 3.12** and [uv](https://docs.astral.sh/uv/)
- A publicly reachable IPv4 address and persistent disk
- A Bittensor wallet with a hotkey **registered on subnet 37**, and TAO for fees
- Subnet 37 alpha for evaluation fees (1 WT per alpha; one SAE evaluation costs 10 WT)
- A trained SAE bundle and disk space for its export. Serving and checks run on CPU.

## 1. Install

```sh
git clone https://github.com/Aurelius-Protocol/Aurelius-Protocol.git
cd Aurelius-Protocol
uv python install 3.12
uv sync --all-packages --extra bt --no-dev --frozen --python 3.12
source .venv/bin/activate
```

The frozen [lockfile](uv.lock) pins the miner's complete dependency set. The `bt` extra installs
Bittensor SDK and `btcli` **11.3.7**, Bittensor Core **0.1.14** and Typer **0.29.3**. The
runtime uses cryptography **51.0.0**, py-sr25519-bindings **0.2.4**, base58 **2.1.1** and
websocket-client **1.9.2**. CI uses uv **0.13.12** on Python 3.11 and 3.12. Training dependencies
are separate, and the [lane guides](lanes/README.md) document evaluator compatibility.

### Update from main

Run these commands from your existing miner checkout. For funding, update the checkout on
your wallet machine.

```sh
git switch main
git pull --ff-only origin main
uv sync --all-packages --extra bt --no-dev --frozen --python 3.12
source .venv/bin/activate
```

## 2. Prepare your wallet

The serving machine needs only your hotkey, never your private coldkey. If you don't have a
registered hotkey yet, follow the [Bittensor mining guide](https://www.bittensor.com/docs/guides/mining).
The miner uses standard SR25519 hotkeys for work authorization and validator requests.

On your wallet machine, create a hotkey-only copy of the wallet:

```sh
python scripts/prepare_wallet_view.py --source "$HOME/.bittensor/wallets" \
  --output "$PWD/miner-wallets" --wallet miner --hotkey default \
  --hotkey-ss58 YOUR_REGISTERED_HOTKEY_SS58
```

Use your own wallet and hotkey names. Copy the generated `miner-wallets` directory to the serving
machine, keeping its permissions (`0700` directories, `0600` files), and set
`AURELIUS_BT_WALLET_PATH` to its absolute path.

## 3. Configure and serve

```sh
cp serve.env.example .env
# Edit .env: replace every REPLACE_WITH value.
set -a
. ./.env
set +a
export AURELIUS_RUNTIME_SPEC_PIN=603
export AURELIUS_RUNTIME_TRANSACTION_VERSION_PIN=3
umask 077
mkdir -p "$AURELIUS_MINER_DATA" "$AURELIUS_AXON_PUBLISH_STATE_DIR" \
  "$(dirname "$AURELIUS_BITTENSOR_NONCE_DB")" "$(dirname "$AURELIUS_MINER_JOURNAL")"
chmod 700 "$AURELIUS_AXON_PUBLISH_STATE_DIR"
aurelius-miner serve --netuid "$NETUID" --port 8091
```

- When upgrading an existing install, set `AURELIUS_RUNTIME_SPEC_PIN=603` and
  `AURELIUS_RUNTIME_TRANSACTION_VERSION_PIN=3` in the serving environment. Preserve your
  previous Axon journal and reconcile any pending publication before switching
  `AURELIUS_AXON_PUBLISH_STATE_DIR` to the new runtime directory and restarting the miner.
- Allow inbound **TCP 8091**. Behind NAT, forward your advertised port to it. Keep port **8092**
  (local health check) private.
- The first `serve` or `fund` shows the [incentive terms](INCENTIVES.md) and asks you to confirm
  you have read and agree to them. Under a process supervisor or Docker with no terminal, set
  `AURELIUS_ACCEPT_INCENTIVES=yes` or pass `--accept-incentives`.
- `serve` runs in the foreground. Leave it running and use a second terminal, with the same
  `.env` exported, for everything else. Run it under a supervisor in production.
- Keep the wallet and state directories across restarts. Never delete the journals to force a
  resubmission.

Check that it is up:

```sh
curl --fail http://127.0.0.1:8092/health                 # on the miner
curl --fail http://YOUR_PUBLIC_IPV4:8091/health          # from another machine
```

Expect HTTP 200, `status: "ok"` and your hotkey. Health returns HTTP 503 when the finalized
validator permit set sees no advancing finalized block for three sync intervals, with a
minimum of 90 seconds.
The miner resumes normal query handling after a successful refresh. Stage a candidate for the
task and window the validator requests.

### Optional read-only runtime admission

To keep serving an already-published Axon across a compatible Finney upgrade, point
`AURELIUS_AXON_DISCOVERY_CONFIG` at a local JSON file with three fields:

- `root` holds the trusted catalog root and its public verification keys.
- `catalog_url` names the signed mainnet catalog over HTTPS. An in-cluster deployment
  may use HTTP for a `.svc.cluster.local` mirror.
- `corroborating_rpc` names an independent WSS Finney provider.

The catalog must grant `metagraph-v11-v1` to the exact installed miner bundle. To get
that bundle fingerprint, call `installed_bundle_sha256()` from
`subnet.miner.finalized_discovery` in the miner's environment. Keep the miner data
directory private and preserve its catalog sequence database across restarts.

With an applicable grant, the miner verifies its existing Axon and validator permits
at the same corroborated finalized block. Axon publication, pending submission
recovery and funding continue to require their exact reviewed runtime.

## 4. Fund evaluations

The Finney 603/3 profile covers Axon serving only. Legacy funding stays closed on 602 and 603.
Do not use an older runtime pin to attempt a purchase.

Native-alpha funding (`aurelius-miner fund --method legacy`) supports Finney runtime **600**
with transaction version **3**. [Update from main](#update-from-main) before funding. The client
checks the exact finalized runtime code and metadata against its reviewed profile and requires
matching funding terms from Central before it unlocks the coldkey or submits a transfer.

Evaluations are paid in work-tokens (WT), bought with subnet 37 alpha. Run `fund` on your
**wallet machine**, using the coldkey that owns your registered hotkey. Set
`AURELIUS_BT_WALLET`, `AURELIUS_BT_HOTKEY`, and `AURELIUS_BT_WALLET_PATH` for your
[hotkey-only wallet view](#2-prepare-your-wallet). Point `--wallet-path` at the directory
containing your full wallet.

```sh
aurelius-miner fund --method legacy --alpha 10 --wallet-name miner --hotkey-name default \
  --wallet-path "$HOME/.bittensor/wallets" --intent-dir "$PWD/funding/purchase-001"
# Review the amount, destination and fee, then rerun the same command with --execute.
```

- A signed WT receipt confirms the credit.
- If funding stops with an error or the result is pending, rerun the command without
  `--execute` and keep the same `--intent-dir`. Once submission has been attempted, the miner
  checks that attempt without sending another transfer. Use a new directory only for a new purchase.
- Check your balance with `aurelius-miner economics --netuid 37`.

Buying WT does not improve your score, and the alpha you spend no longer counts toward your
payout multiplier. See [INCENTIVES.md](INCENTIVES.md#work-tokens).

### Gamma funding

Run `aurelius-miner fund --method gamma` to check current availability. Gamma purchases
require a registered Aurelius service and a signed Central purchase policy for the finalized
runtime. The check reports Central's reason when Gamma is unavailable. See the [Gamma funding guide](docs/gamma-funding.md).

## 5. Build and submit

Use [Qwen2.5 Layer-19 SAEBench](lanes/qwen25.md) to train and export the bundle, check it, upload
it, and stage it. Export the same environment used by `serve` in the shell you use for
submission commands.

```sh
aurelius-sae lanes
aurelius-sae preview --lane qwen25_saebench_l19_v1
```

The Qwen guide shows how to find the exact attempt and check charge or refund status. A validator
must pull the staged candidate and Central must accept its charge. OLMo uses a separate
[submission and result workflow](lanes/lane1.md#prepare-upload-and-commit).

## Optional OLMo winner renewal

This helper applies to the legacy OLMo competition during its transition. Stop it before
[OLMo intake closes](INCENTIVES.md#lane-budgets). Keep `aurelius-miner serve` running separately.

**Holding the incumbent title is free:** empty epochs retain it until a challenger wins under
the comparison rules. Reference comparisons do not charge the incumbent. **Earning rewards
requires eligibility:** the current paid result stays fresh for 3,600 blocks (about 12 hours
at 12 seconds/block). There is a conditional, bounded 48-hour payout grace; it is not a new
paid result or a promise of uninterrupted rewards. Another accepted evaluation currently costs
10 WT, even if it loses. Automatic renewal does not change these rules.

After your first winning evaluation, use the JSON output saved from `aurelius-sae prepare`
(the same artifact, original slot/epoch and your hotkey). Save the original prepare
command's output with `> prepared.json` when staging that submission:

```sh
# Keep this persistent state on disk; the directory must already exist.
mkdir -p "$AURELIUS_MINER_DATA/renewal"
aurelius-sae renew init \
  --state "$AURELIUS_MINER_DATA/renewal/state.json" \
  --candidate prepared.json --bundle "$BUNDLE" --hotkey "$HOTKEY_SS58" \
  --max-wt 100 --max-price-wt 10 --lead-blocks 1200

# Run alongside serve; supervise/restart this process as you do the miner.
aurelius-sae renew run --state "$AURELIUS_MINER_DATA/renewal/state.json"
```

`--max-wt 100` authorizes **at most 100 WT of additional renewal submissions** for this plan;
the original submission is excluded. At 10 WT each, that is at most ten renewal attempts.
It is a lifetime cap, not a daily allowance. Each attempt reserves the maximum signed announced
price (including a queued change) **before staging**. `--max-price-wt 10` refuses higher prices.
Refunds, failed attempts, unknown outcomes and restarts do not replenish the reserved budget.
Status reports reserved authorization, which can exceed actual charges when admission fails.
The cap covers this plan only: manual submissions and other plans are separate. Use one plan
per hotkey/pool; keep its state, journal, and bundle across restarts. Do not delete state to
restart a stopped/exhausted plan: that would create a new spending authorization.

Every 300 seconds by default, renewal checks finalized chain state, signed configuration/prices,
funding, the exact winning result and recent incumbent evidence. It stages the same bundle for a
new window through the ordinary submission path. It never buys WT, signs with a coldkey, charges
locally, crowns a winner or changes weights. The serving miner and normal validator perform the
usual signed submission and server-side charge.

The default lead is 1,200 blocks (about four hours). The public helper uses the original
commitment start as a **conservative lower bound** for result freshness, so it may renew earlier
than the actual payout deadline. It is not a precise 12-hour billing timer. Evaluation latency,
missed polls and unavailable evidence can still create gaps; grace is not used to reset a timer.
A missing/non-winning seed never starts paid work. Once staged, it waits for that result before
another reservation. A failed/non-winning renewal or evaluation timeout stops the plan for review;
missing chain/config/price/title evidence holds staging. A different observed incumbent stops it.

```sh
aurelius-sae renew status --state "$AURELIUS_MINER_DATA/renewal/state.json"
aurelius-sae renew stop --state "$AURELIUS_MINER_DATA/renewal/state.json"
# Alternative to a long-running process: run this every five minutes using your scheduler.
aurelius-sae renew run --once --state "$AURELIUS_MINER_DATA/renewal/state.json"
```

`stop` disables its currently staged candidate and preserves every reservation. It cannot cancel
a work authorization already served or a charge already accepted. Interrupted/unknown attempts
remain reserved for manual review. Protect the state directory like your miner journal.

## Environment variables

Start from [serve.env.example](serve.env.example). The miner does **not** load `.env` by itself; export it
as shown above.

### You must set

| Variable | Value | Purpose |
| --- | --- | --- |
| `SUBSTRATE_URL` | Your Bittensor mainnet `wss://` endpoint | Chain reads and endpoint publication. Plain `wss://host` URLs and OnFinality API-key URLs are accepted. An archive node is recommended. |
| `AURELIUS_BT_WALLET` | Your wallet name | Wallet directory under `AURELIUS_BT_WALLET_PATH`. |
| `AURELIUS_BT_HOTKEY` | Your hotkey name | The hotkey the miner signs with. |
| `AURELIUS_BT_WALLET_PATH` | Absolute path | The hotkey-only wallet copy from step 2. |
| `AURELIUS_AXON_EXTERNAL_IP` | Your public IPv4 | Address advertised on-chain. |
| `AURELIUS_AXON_EXTERNAL_PORT` | `8091` | Advertised port. |
| `AURELIUS_AXON_PUBLISH_STATE_DIR` | Absolute directory (`0700`) | Endpoint-publication state. |
| `AURELIUS_AXON_PUBLICATION_MODE` | `guarded` (default) or `read-only` | In read-only mode, require finalized discovery and an exact existing Axon even on the pinned runtime. Never submit an Axon update. |
| `AURELIUS_BITTENSOR_NONCE_DB` | Absolute SQLite path | Replay protection. |
| `AURELIUS_MINER_DATA` | Absolute directory | Staging pool and incentive acceptance. |
| `AURELIUS_MINER_JOURNAL` | Absolute SQLite path | Your submission and accounting history. |
| `AURELIUS_ACCEPT_INCENTIVES` | `yes`, only after reading [INCENTIVES.md](INCENTIVES.md) | Agreement for runs without a terminal. |

### Leave as supplied

`NETUID`, `CENTRAL_API_URL`, `AURELIUS_CHAIN`, `CHAIN_ID`, `AURELIUS_AXON_EXPECTED_CHAIN_NAME`,
`AURELIUS_AXON_EXPECTED_GENESIS_HASH`, `AURELIUS_REQUIRE_HOTKEY_ONLY_WALLET` and
`AURELIUS_MINER_HTTP_PORT`.

`AURELIUS_RUNTIME_SPEC_PIN` (`603`) and `AURELIUS_RUNTIME_TRANSACTION_VERSION_PIN` (`3`) must
match the [finalized chain runtime](lanes/lane1.md#read-the-finalized-chain-head). After a chain upgrade, update this repository and its pins together; the miner refuses a mismatch.

### Optional

| Variable | Default | Purpose |
| --- | --- | --- |
| `AURELIUS_AXON_ALLOWED_CIDRS` | unset | Only when your advertised address is not a public IPv4: the networks, as CIDRs, it may come from. They must not be globally routable. A public address needs nothing here. |
| `AURELIUS_AXON_MAX_FEE_TAO` | `0.01` | Maximum endpoint-publication fee in TAO. |
| `AURELIUS_MINER_MAX_CONCURRENT_REQUESTS` | `32` | Concurrent requests (`1`–`256`). |
| `AURELIUS_MINER_SOCKET_TIMEOUT_S` | `5` | Socket timeout in seconds (up to `60`). |
| `AURELIUS_MINER_MAX_QUERIES_PER_CALLER` | `60` | Per-caller query limit per window; `0` disables it. |
| `AURELIUS_MINER_CALLER_WINDOW_S` | `60` | Rate-limit window in seconds. |
| `AURELIUS_MINER_STATUS_INTERVAL_S` | `300` | Console status interval; `0` disables it. |

## Miner commands

Run `aurelius-miner <command> --help` for all options.

| Command | What it does |
| --- | --- |
| `serve` | Publish your endpoint and serve staged candidates. |
| `fund --alpha N ...` | Buy WT with alpha (preview by default; `--execute` to send). |
| `fund --method gamma ...` | Check availability, prepare a Gamma spend, submit it once, and verify the signed WT receipt. |
| `economics --netuid 37` | Your shared WT balance, published price policy, active managed tariffs and recent receipts. |
| `balance --lane qwen25_saebench_l19_v1` | Check whether your account can afford a Qwen evaluation. Use `--task-type interp_sae` for legacy OLMo. |
| `validate` | Check staged candidates against the selected schemas. |
| `ready --lane qwen25_saebench_l19_v1 --fanout-window ID` | Check the finalized window, Qwen staging pool and serving hotkey. `--local-only` skips the finalized-window check. Use `--task-type interp_sae` for OLMo. |
| `pool list` / `pool enable ID` / `pool disable ID` | Manage staged candidates. |
| `status` | Print your local submission journal. |
| `observe --netuid 37` | Refresh charge and refund observations. |
| `dashboard --port 8093` | Local read-only dashboard of your submissions. |

`aurelius-sae lanes` lists signed lane IDs, task types and legacy slots. Use `--lane` with
`artifact-config`, `check`, `preview`, `prepare`, `aurelius-sae-upload` and
`aurelius-sae-stage` for Qwen. The OLMo equivalents use `--slot-id`. Both competitions share
the local journal and `aurelius-sae status --accounting`.

Run `aurelius-sae crowns` to see who holds each lane and the scores recorded for the winner.
Use `aurelius-sae crowns --attempt-id ID` to [compare a completed managed attempt](lanes/README.md#compare-with-the-current-holder).

Add `--eligibility` to the Qwen bundle check to measure the three eligibility gates locally
on a versioned public sample. See the [Qwen preflight guide](lanes/qwen25.md#local-eligibility-preflight).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Install fails | Use Python 3.11/3.12 and the frozen lockfile with the `bt` extra. |
| Wallet rejected at startup | Wallet layout and names, `0700`/`0600` permissions, and no private coldkey on the server. |
| Runtime pin mismatch | The chain was upgraded. Update this repository and the pins in `.env`. |
| Incentive terms not accepted | Run `serve` in a terminal and answer `y`, or set `AURELIUS_ACCEPT_INCENTIVES=yes`. |
| `/health` unreachable | Check the bind port, advertised IP and port, firewall or NAT, and miner logs. HTTP 503 means the miner cannot confirm readiness. |
| Config signature error | Don't set `CONFIG_SIGNING_PUBKEY`; check you can reach `CENTRAL_API_URL`. |
| `fund` refuses or balance is unknown | Check the preview output and your receipts; don't send funds to an address the command hasn't confirmed. |
| Miner healthy but no submissions | `pool list`, `validate`, the previewed window and `ready` with your lane and exact window. Uploading alone does not submit. |

Code and documentation are governed by [LICENSE](LICENSE).
