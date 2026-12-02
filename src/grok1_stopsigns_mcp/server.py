# Copyright 2026 fitzyracing1. Licensed under the Apache License, Version 2.0.
"""MCP server: Grok-1 stop-sign speculative decoding as tools.

Run over stdio (default, for Grok Build / Cursor plugins) or streamable HTTP (to host it
by URL):

    grok1-stopsigns-mcp                                   # stdio
    grok1-stopsigns-mcp --transport http --port 8765      # http://127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import os
from typing import Annotated, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from . import __version__
from .backends import BACKENDS, BackendPool, backend_catalog, grok_stop_signs

INSTRUCTIONS = """\
Stop signs: a small "driver" model drafts tokens, and the big "checker" model (Grok-1)
verifies the whole draft in one pass whenever a stop-sign policy fires. Verification is
greedy, so the output is identical to plain greedy decoding, token for token, while the
checker runs fewer times. Use backend "grok1-tiny" (CPU, random weights, gibberish text)
to see the mechanics; "hf" for real Hugging Face models; "grok1" for a full Grok-1
checkpoint (untested, needs ~8 large GPUs)."""

POLICIES = [
    {"policy": "every:N", "example": "every:4",
     "description": "Stop sign after every N drafted tokens (classic fixed-length speculation)."},
    {"policy": "sentence[:M]", "example": "sentence",
     "description": "Stop at a token containing . ? ! ; or : (or after M tokens, default 16)."},
    {"policy": "conf:T", "example": "conf:0.5",
     "description": "Stop when the driver's top-token probability drops below T "
                    "(max 16 tokens per draft)."},
    {"policy": "A,B,...", "example": "sentence,conf:0.5,every:8",
     "description": "Combine policies; the first one to fire stops the draft."},
]

DEFAULT_BENCH_POLICIES = ["every:2", "every:4", "every:8", "sentence", "conf:0.5"]
MAX_PROMPT_CHARS = 4000

pool = BackendPool()
mcp = FastMCP("grok1-stopsigns", instructions=INSTRUCTIONS)


def _check_policy(policy: str) -> str:
    policy = (policy or "").strip()
    grok_stop_signs().parse_policy(policy)  # raises ValueError with a clear message
    return policy


def _check_inputs(prompt: str, max_new_tokens: int, cap: int) -> None:
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt is longer than {MAX_PROMPT_CHARS} characters")
    if not 1 <= max_new_tokens <= cap:
        raise ValueError(f"max_new_tokens must be between 1 and {cap} for this backend")


def _stats(d, walk_passes: int) -> dict:
    n = len(d.new_token_ids)
    return {
        "new_tokens": n,
        "checker_passes": d.checker_passes,
        "walk_checker_passes": walk_passes,
        "checker_passes_saved": walk_passes - d.checker_passes,
        "checker_pass_reduction": round(walk_passes / d.checker_passes, 3)
        if d.checker_passes else None,
        "driver_passes": d.driver_passes,
        "accepted_draft_tokens": d.accepted_draft,
        "rejected_draft_tokens": d.rejected_draft,
        "bonus_tokens": d.bonus_tokens,
        "stop_signs": d.stop_signs,
        "acceptance_rate": round(d.accepted_draft / (d.accepted_draft + d.rejected_draft), 3)
        if (d.accepted_draft + d.rejected_draft) else None,
        "wall_time_s": round(d.wall_time_s, 4),
    }


@mcp.tool()
def list_policies() -> dict:
    """List the stop-sign policies you can pass to generate and benchmark."""
    return {"policies": POLICIES, "default": "every:4"}


@mcp.tool()
def list_backends() -> dict:
    """List model backends, what each needs, and whether it is tested."""
    return {"backends": backend_catalog(), "loaded": pool.loaded()}


@mcp.tool()
def generate(
    prompt: Annotated[str, Field(description="Text to continue.")],
    policy: Annotated[str, Field(description="Stop-sign policy, e.g. every:4, sentence, "
                                             "conf:0.5, or a comma combo.")] = "every:4",
    max_new_tokens: Annotated[int, Field(description="Tokens to generate (grok1-tiny caps "
                                                     "at 64).")] = 32,
    backend: Annotated[str, Field(description="grok1-tiny (CPU demo), hf, or grok1 "
                                              "(untested).")] = "grok1-tiny",
    check_lossless: Annotated[bool, Field(description="Also run plain greedy decoding and "
                                                      "compare outputs and timing.")] = False,
    hf_driver: Annotated[Optional[str], Field(description="hf backend only: small drafting "
                                                          "model, e.g. distilgpt2.")] = None,
    hf_checker: Annotated[Optional[str], Field(description="hf backend only: big checking "
                                                           "model, e.g. gpt2.")] = None,
) -> dict:
    """Generate text with stop-sign speculative decoding (greedy, lossless).

    Returns the text plus stats: checker passes used and saved versus plain greedy
    (one checker pass per token), driver passes, accepted/rejected draft tokens, stop
    signs and wall time. With check_lossless it also runs plain greedy decoding and
    reports whether the outputs are identical and the measured speedup.
    """
    policy = _check_policy(policy)
    with pool.lock:
        b = pool.get(backend, hf_driver, hf_checker)
        _check_inputs(prompt, max_new_tokens, b.max_new_tokens_cap)
        d = b.drive(prompt, max_new_tokens, policy)
        w = b.walk(prompt, max_new_tokens) if check_lossless else None
    out = {
        "backend": backend,
        "policy": policy,
        "text": d.text,
        "stats": _stats(d, w.checker_passes if w else len(d.new_token_ids)),
    }
    if w is not None:
        out["lossless"] = {
            "checked": True,
            "identical": w.new_token_ids == d.new_token_ids,
            "plain_greedy_text": w.text,
            "plain_greedy_wall_time_s": round(w.wall_time_s, 4),
            "speedup": round(w.wall_time_s / d.wall_time_s, 3) if d.wall_time_s else None,
        }
    else:
        out["lossless"] = {"checked": False,
                           "note": "Pass check_lossless=true to compare with plain greedy."}
    if backend == "grok1-tiny":
        out["note"] = ("grok1-tiny has random weights, so the text is gibberish; the stats "
                       "and the lossless check are what it demonstrates.")
    elif backend == "grok1":
        out["note"] = "Full-size Grok-1 backend is untested."
    return out


@mcp.tool()
def benchmark(
    policies: Annotated[Optional[list[str]], Field(description="Policies to compare; "
                                                               "default a standard set.")] = None,
    prompt: Annotated[str, Field(description="Prompt to continue.")] =
        "The answer to life the universe and everything is of course",
    max_new_tokens: Annotated[int, Field(description="Tokens per run.")] = 32,
    backend: Annotated[str, Field(description="grok1-tiny, hf, or grok1.")] = "grok1-tiny",
    hf_driver: Annotated[Optional[str], Field(description="hf backend only.")] = None,
    hf_checker: Annotated[Optional[str], Field(description="hf backend only.")] = None,
) -> dict:
    """Compare plain greedy ("walk") against each stop-sign policy ("drive").

    One walk baseline, then one drive per policy, each checked for identical output.
    Reports checker passes, passes saved, acceptance rate, wall time and speedup.
    """
    policies = [_check_policy(p) for p in (policies or DEFAULT_BENCH_POLICIES)]
    if not 1 <= len(policies) <= 12:
        raise ValueError("give between 1 and 12 policies")
    with pool.lock:
        b = pool.get(backend, hf_driver, hf_checker)
        _check_inputs(prompt, max_new_tokens, b.max_new_tokens_cap)
        w = b.walk(prompt, max_new_tokens)
        rows = []
        for p in policies:
            d = b.drive(prompt, max_new_tokens, p)
            rows.append({
                "policy": p,
                "lossless": d.new_token_ids == w.new_token_ids,
                **_stats(d, w.checker_passes),
                "speedup": round(w.wall_time_s / d.wall_time_s, 3) if d.wall_time_s else None,
            })
    return {
        "backend": backend,
        "backend_info": b.describe(),
        "prompt": prompt,
        "walk": {"checker_passes": w.checker_passes, "wall_time_s": round(w.wall_time_s, 4),
                 "new_tokens": len(w.new_token_ids)},
        "results": rows,
        "all_lossless": all(r["lossless"] for r in rows),
        "note": "Speedup is wall time; on CPU and with tiny models driving is often slower "
                "even when it saves checker passes. The win needs a big checker on a GPU.",
    }


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--transport", choices=["stdio", "http", "streamable-http"],
                    default=os.environ.get("STOPSIGNS_MCP_TRANSPORT", "stdio"))
    ap.add_argument("--host", default=os.environ.get("STOPSIGNS_MCP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("STOPSIGNS_MCP_PORT", "8765")))
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.settings.host = a.host
        mcp.settings.port = a.port
        mcp.run("streamable-http")


if __name__ == "__main__":
    main()
