"""Start the MCP server (stdio and streamable HTTP) and call its tools over MCP."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
try:
    from mcp.client.streamable_http import streamable_http_client
except ImportError:  # older mcp
    from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

pytestmark = pytest.mark.anyio

PROMPTS = [
    "The answer to life the universe and everything is of course",
    "Stop signs let the driver go fast",
    "Write a haiku about a race car",
]
TOOLS = {"generate", "benchmark", "list_policies", "list_backends"}


def _payload(result) -> dict:
    assert not result.isError, result.content
    if result.structuredContent is not None:
        sc = result.structuredContent
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


@asynccontextmanager
async def stdio_session():
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "grok1_stopsigns_mcp"], env=dict(os.environ))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            yield s


@pytest.fixture(scope="module")
def http_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "grok1_stopsigns_mcp", "--transport", "http",
                             "--port", str(port)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.3)
    else:
        proc.kill()
        pytest.fail("http server did not start")
    yield f"http://127.0.0.1:{port}/mcp"
    proc.terminate()
    proc.wait(timeout=20)


async def test_stdio_tools_and_lossless():
    async with stdio_session() as s:
        names = {t.name for t in (await s.list_tools()).tools}
        assert TOOLS <= names

        pol = _payload(await s.call_tool("list_policies", {}))
        assert {p["example"] for p in pol["policies"]} >= {"every:4", "sentence", "conf:0.5"}

        backs = _payload(await s.call_tool("list_backends", {}))
        assert [b["name"] for b in backs["backends"]] == ["grok1-tiny", "grok1", "hf"]

        for prompt in PROMPTS:
            for policy in ["every:4", "sentence", "conf:0.5", "sentence,conf:0.5,every:6"]:
                out = _payload(await s.call_tool("generate", {
                    "prompt": prompt, "policy": policy, "max_new_tokens": 20,
                    "check_lossless": True}))
                assert out["lossless"]["identical"] is True, (prompt, policy)
                assert out["text"] == out["lossless"]["plain_greedy_text"]
                st = out["stats"]
                assert st["accepted_draft_tokens"] + st["rejected_draft_tokens"] \
                    + st["bonus_tokens"] == st["new_tokens"]
                assert st["checker_passes"] == st["stop_signs"]
                assert st["checker_passes_saved"] == st["walk_checker_passes"] \
                    - st["checker_passes"]

        # The layer-skip driver must actually save Grok-1 checker passes.
        out = _payload(await s.call_tool("generate", {"prompt": PROMPTS[0], "policy": "every:4",
                                                      "max_new_tokens": 24}))
        assert out["stats"]["checker_passes"] < out["stats"]["walk_checker_passes"]


async def test_stdio_benchmark():
    async with stdio_session() as s:
        out = _payload(await s.call_tool("benchmark", {
            "policies": ["every:2", "every:8", "conf:0.9"], "max_new_tokens": 16}))
        assert out["all_lossless"] is True
        assert [r["policy"] for r in out["results"]] == ["every:2", "every:8", "conf:0.9"]
        assert out["walk"]["checker_passes"] == 16


async def test_stdio_errors_are_tool_errors():
    async with stdio_session() as s:
        bad = await s.call_tool("generate", {"prompt": "hi", "policy": "nope:3"})
        assert bad.isError
        big = await s.call_tool("generate", {"prompt": "hi", "max_new_tokens": 1000})
        assert big.isError
        full = await s.call_tool("generate", {"prompt": "hi", "backend": "grok1"})
        assert full.isError and "GROK1_CHECKPOINT_DIR" in full.content[0].text


async def test_streamable_http(http_server):
    async with streamable_http_client(http_server) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            assert TOOLS <= {t.name for t in (await s.list_tools()).tools}
            out = _payload(await s.call_tool("generate", {
                "prompt": PROMPTS[1], "policy": "every:8", "max_new_tokens": 16,
                "check_lossless": True}))
            assert out["lossless"]["identical"] is True


HF_PAIR = (os.environ.get("TEST_HF_DRIVER", "sshleifer/tiny-gpt2"),
           os.environ.get("TEST_HF_CHECKER", "distilgpt2"))


async def test_hf_backend_lossless():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("stopsigns")
    async with stdio_session() as s:
        out = _payload(await s.call_tool("benchmark", {
            "backend": "hf", "hf_driver": HF_PAIR[0], "hf_checker": HF_PAIR[1],
            "policies": ["every:4", "sentence", "conf:0.5"], "max_new_tokens": 16,
            "prompt": "The quick brown fox"}))
        assert out["all_lossless"] is True
