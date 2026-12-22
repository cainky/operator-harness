# Spend budget (`--max-spend-usd`)


`operator-harness run "..." --max-spend-usd 0.25` exposes an `x402_pay` tool and caps USD spent
through it. **Today the wallet is a mock ledger: no keys, no network, no real money.**
The seam is a `SignerBackend` (`quote()`, `authorize_and_pay()`, `balance_remaining()`) so a
real signer can later run in a separate OS process without engine changes.

- The pre-flight verdict (`ok` / `caution` / `do_not_pay`) comes from the wallet backend, never from the model.
- Policy: `do_not_pay` is a hard deny in every mode (even YOLO); `caution` always prompts (denied when non-interactive); `ok` is allowed, except Safe mode prompts.
- Two caps: the engine tracks spend per run, and the wallet enforces its own cap independently.
- Every attempt, including denied ones, writes a `spend` event (sanitized URL, verdict, policy decision, quoted/settled USD, network, pay_to, tx hash, settlement status). `operator-harness report` summarizes it.
- Optional real pre-flight checks with [paycheck-mcp](https://github.com/cainky/paycheck-mcp) (needs Node 18+). paycheck runs as a separate process; its answers are treated as untrusted text. See below.
- Without `--max-spend-usd` nothing changes: no new tool, no new fields in `run.jsonl`. The budget and `spend` event are additive (minor-release) under the v1 contract.

## Optional: real pre-flight checks with paycheck-mcp

```bash
npm install paycheck-mcp
operator-harness run "buy the data from https://seller.example/api" \
  --max-spend-usd 0.25 --spend-backend paycheck \
  --paycheck-server node_modules/paycheck-mcp/dist/server.js
```

The host sends one unpaid request to each seller URL the model picks (private and non-resolving hosts are refused first), and paycheck returns a verdict and a price. The child process gets a scrubbed environment. **Settlement is still a mock**: no keys exist anywhere yet.
