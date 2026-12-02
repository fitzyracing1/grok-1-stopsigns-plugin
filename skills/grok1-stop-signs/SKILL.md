---
name: grok1-stop-signs
description: Use when the user asks to try, explain, or benchmark Grok-1 stop-sign decoding (a small model drafts, Grok-1 checks at stop signs) with the grok1-stopsigns MCP tools.
---

# Grok-1 stop signs

The `grok1-stopsigns` MCP server runs stop-sign speculative decoding. A small driver
model drafts tokens until a stop-sign policy fires, then the big checker model verifies
the whole draft in one pass. Verification is greedy, so the text is identical to plain
greedy decoding while the checker runs fewer times.

Tools:

- `list_policies`: the policies (`every:N`, `sentence`, `conf:T`, comma combos).
- `list_backends`: `grok1-tiny` (CPU demo, random weights), `hf` (Hugging Face models),
  `grok1` (full checkpoint, untested).
- `generate(prompt, policy, max_new_tokens, backend, check_lossless)`: text plus stats.
- `benchmark(policies, prompt, max_new_tokens, backend)`: walk vs each policy.

When you report results:

- Say that `grok1-tiny` has random weights, so its text is gibberish; the checker passes
  saved and the lossless check are the point.
- Report checker passes saved and wall time separately. Saving passes does not always
  mean faster: on CPU and with tiny models driving is often slower.
- Never claim a speedup for full-size Grok-1; that backend is untested.
