# Copyright 2026 fitzyracing1. Licensed under the Apache License, Version 2.0.
"""Model backends for the stop-sign MCP server.

Every backend exposes the same two decoders, built on the vendored Grok-1 stop-sign code
(``_vendor/grok1/stop_signs.py``, from fitzyracing1/grok-1-stopsigns @ 82a1f0f) or, for
``hf``, on fitzyracing1/stopsigns:

* ``walk``  - plain greedy decoding, one checker (big model) pass per new token.
* ``drive`` - a small driver drafts tokens until a stop sign fires, then the checker
  verifies the whole draft in one pass. Greedy verification keeps the output identical
  to ``walk`` token for token.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor", "grok1")
TOKENIZER_PATH = os.path.join(VENDOR_DIR, "tokenizer.model")

# Grok-1's code imports its siblings as top-level modules (``from model import ...``).
if VENDOR_DIR not in sys.path:
    sys.path.insert(0, VENDOR_DIR)


# Grok-1's model.py logs tensor shapes at INFO on every compile; keep the server quiet.
for _name in ("model", "runners", "checkpoint", "jax._src.xla_bridge"):
    logging.getLogger(_name).setLevel(logging.WARNING)


def grok_stop_signs():
    """Import the vendored Grok-1 stop-sign module (pulls in JAX + Haiku)."""
    import stop_signs  # noqa: E402  (vendored, see NOTICE)

    return stop_signs


@dataclass
class Decoded:
    text: str
    new_token_ids: list
    checker_passes: int
    driver_passes: int
    accepted_draft: int
    rejected_draft: int
    bonus_tokens: int
    stop_signs: int
    wall_time_s: float


class Backend:
    name: str = ""
    max_new_tokens_cap: int = 256

    def walk(self, prompt: str, max_new_tokens: int) -> Decoded:
        raise NotImplementedError

    def drive(self, prompt: str, max_new_tokens: int, policy: str) -> Decoded:
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError


def _to_decoded(res, text: str) -> Decoded:
    return Decoded(
        text=text,
        new_token_ids=[int(t) for t in res.new_token_ids],
        checker_passes=int(res.checker_forwards),
        driver_passes=int(res.driver_forwards),
        accepted_draft=int(res.accepted_draft),
        rejected_draft=int(res.rejected_draft),
        bonus_tokens=int(res.bonus_tokens),
        stop_signs=int(res.stop_signs),
        wall_time_s=float(res.elapsed_s),
    )


class _GrokBackend(Backend):
    """Shared walk/drive for Grok-1 oracles (tiny or full size)."""

    driver: Any
    checker: Any
    tokenizer: Any
    pad_len: int

    def _ids(self, prompt: str, max_new_tokens: int) -> list:
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("prompt encodes to zero tokens; give it some text")
        if len(ids) + max_new_tokens > self.pad_len:
            raise ValueError(
                f"prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens}) exceeds this "
                f"backend's context of {self.pad_len} tokens; shorten the prompt"
            )
        return ids

    def walk(self, prompt: str, max_new_tokens: int) -> Decoded:
        ss = grok_stop_signs()
        ids = self._ids(prompt, max_new_tokens)
        res = ss.walk(self.checker, ids, max_new_tokens=max_new_tokens,
                      eos_id=ss.GROK1_EOS_TOKEN)
        return _to_decoded(res, self.tokenizer.decode(res.new_token_ids))

    def drive(self, prompt: str, max_new_tokens: int, policy: str) -> Decoded:
        ss = grok_stop_signs()
        ids = self._ids(prompt, max_new_tokens)
        res = ss.drive(self.driver, self.checker, ids, max_new_tokens=max_new_tokens,
                       policy=ss.parse_policy(policy), eos_id=ss.GROK1_EOS_TOKEN)
        return _to_decoded(res, self.tokenizer.decode(res.new_token_ids))


class Grok1TinyBackend(_GrokBackend):
    """Grok-1's real architecture and tokenizer, shrunk, with random weights, on CPU.

    Checker: 4 decoder layers (8-expert top-2 MoE, GQA, RoPE, 131,072-token vocab).
    Driver: the checker's first layer (layer-skip / self-speculative), so no extra weights.
    The weights are random, so the text is gibberish; this backend exists to show and test
    the mechanics (lossless output, checker passes saved) with no GPU and no download.
    """

    name = "grok1-tiny"
    max_new_tokens_cap = 64

    def __init__(self, checker_layers: int = 4, driver_layers: int = 1, pad_len: int = 128,
                 seed: int = 0):
        import sentencepiece

        ss = grok_stop_signs()
        self.checker_layers = checker_layers
        self.driver_layers = driver_layers
        self.pad_len = pad_len
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=TOKENIZER_PATH)
        mesh = ss.cpu_mesh()
        ck_cfg = ss.tiny_grok1_config(num_layers=checker_layers)
        params = ss.random_params(ck_cfg, mesh, seed=seed)
        decode = self.tokenizer.id_to_piece
        self.checker = ss.GrokGreedyLM(ck_cfg, params, mesh, pad_len, decode=decode)
        self.driver = ss.GrokGreedyLM(
            ss.tiny_grok1_config(num_layers=driver_layers),
            ss.truncate_params(params, driver_layers), mesh, pad_len, decode=decode,
        )
        # Compile both models once so the first tool call's timing is fair.
        warm = self.tokenizer.encode("warm up")
        self.checker.greedy_token(warm)
        self.driver.greedy_token(warm)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "status": "tested (CPU, CI)",
            "checker": f"tiny Grok-1, {self.checker_layers} layers, random weights (seed 0)",
            "driver": f"first {self.driver_layers} layer(s) of the checker (layer-skip)",
            "tokenizer": "Grok-1 SentencePiece tokenizer (131,072 tokens)",
            "context_tokens": self.pad_len,
            "max_new_tokens_cap": self.max_new_tokens_cap,
            "note": "Random weights: the text is gibberish. Use it to see lossless output "
                    "and checker passes saved, not quality or speed.",
        }


class Grok1FullBackend(_GrokBackend):
    """Full-size Grok-1 (314B) from a local checkpoint. UNTESTED.

    Needs the open Grok-1 checkpoint (``GROK1_CHECKPOINT_DIR``, the folder that holds
    ``ckpt-0``), JAX with CUDA, and about 8 large GPUs (``GROK1_MESH``, default ``1,8``).
    The driver is Grok-1 truncated to its first ``GROK1_DRIVER_LAYERS`` layers (default 8).
    """

    name = "grok1"
    max_new_tokens_cap = 256

    def __init__(self):
        ckpt = os.environ.get("GROK1_CHECKPOINT_DIR")
        if not ckpt or not os.path.isdir(ckpt):
            raise RuntimeError(
                "backend 'grok1' needs GROK1_CHECKPOINT_DIR set to a folder holding the Grok-1 "
                "checkpoint (ckpt-0). It also needs JAX with CUDA and ~8 large GPUs, and it is "
                "untested. Use backend 'grok1-tiny' (CPU) or 'hf' instead."
            )
        ss = grok_stop_signs()
        import runners  # vendored

        mesh = tuple(int(x) for x in os.environ.get("GROK1_MESH", "1,8").split(","))
        self.driver_layers = int(os.environ.get("GROK1_DRIVER_LAYERS", "8"))
        self.pad_len = int(os.environ.get("GROK1_PAD_LEN", "1024"))
        ckpt_path = os.path.join(ckpt, "")
        inference_runner = runners.InferenceRunner(
            pad_sizes=(self.pad_len,),
            runner=runners.ModelRunner(model=ss.grok1_config(), bs_per_device=0.125,
                                       checkpoint_path=ckpt_path),
            name="local",
            load=ckpt_path,
            tokenizer_path=TOKENIZER_PATH,
            local_mesh_config=mesh,
            between_hosts_config=(1, 1),
        )
        inference_runner.initialize()
        self.driver, self.checker = runners.make_stop_sign_models(
            inference_runner, driver_layers=self.driver_layers, pad_len=self.pad_len)
        self.tokenizer = inference_runner.tokenizer

    def describe(self) -> dict:
        return _grok1_full_info() | {"status": "UNTESTED (loaded)",
                                     "driver_layers": self.driver_layers}


def _grok1_full_info() -> dict:
    return {
        "name": "grok1",
        "status": "UNTESTED",
        "checker": "full Grok-1 (314B MoE) from GROK1_CHECKPOINT_DIR",
        "driver": "Grok-1 truncated to its first GROK1_DRIVER_LAYERS layers (default 8)",
        "needs": "Grok-1 checkpoint (~300 GB), JAX with CUDA, ~8 large GPUs",
        "configured": bool(os.environ.get("GROK1_CHECKPOINT_DIR")),
        "max_new_tokens_cap": Grok1FullBackend.max_new_tokens_cap,
    }


class HFBackend(Backend):
    """Any Hugging Face causal LM pair that shares a tokenizer (fitzyracing1/stopsigns)."""

    name = "hf"
    max_new_tokens_cap = 256

    def __init__(self, driver: str, checker: str, device: Optional[str] = None):
        try:
            from stopsigns import engine
            from stopsigns.hf import load_pair
            from stopsigns.policies import parse_policy
        except ImportError as e:  # pragma: no cover - depends on extras
            raise RuntimeError(
                "backend 'hf' needs the [hf] extra: pip install "
                "'grok1-stopsigns-mcp[hf]' (torch, transformers, stopsigns)"
            ) from e
        if device is None:
            device = os.environ.get("STOPSIGNS_DEVICE")
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.driver_name, self.checker_name = driver, checker
        self._engine, self._parse = engine, parse_policy
        self.driver, self.checker = load_pair(driver, checker, device=device)
        warm = self.checker.encode("warm up")
        self._engine.walk(self.checker, warm, max_new_tokens=1)
        self._engine.walk(self.driver, warm, max_new_tokens=1)

    def _ids(self, prompt: str) -> list:
        ids = self.checker.encode(prompt)
        if not ids:
            raise ValueError("prompt encodes to zero tokens; give it some text")
        return ids

    def walk(self, prompt: str, max_new_tokens: int) -> Decoded:
        res = self._engine.walk(self.checker, self._ids(prompt), max_new_tokens=max_new_tokens,
                                eos_id=self.checker.eos_id)
        return _to_decoded(res, self.checker.decode_ids(res.new_token_ids))

    def drive(self, prompt: str, max_new_tokens: int, policy: str) -> Decoded:
        res = self._engine.drive(self.driver, self.checker, self._ids(prompt),
                                 max_new_tokens=max_new_tokens, policy=self._parse(policy),
                                 eos_id=self.checker.eos_id)
        return _to_decoded(res, self.checker.decode_ids(res.new_token_ids))

    def describe(self) -> dict:
        return {
            "name": self.name,
            "status": "tested (CPU in CI with tiny models; GPU by hand on an RTX 5070)",
            "driver": self.driver_name,
            "checker": self.checker_name,
            "device": self.device,
            "max_new_tokens_cap": self.max_new_tokens_cap,
        }


class BackendPool:
    """Lazily builds and caches backends; one lock because models are not thread-safe."""

    def __init__(self):
        self._cache: dict = {}
        self.lock = threading.Lock()

    def get(self, backend: str, driver: Optional[str] = None,
            checker: Optional[str] = None) -> Backend:
        if backend == "grok1-tiny":
            key: tuple = (backend,)
            factory: Callable[[], Backend] = Grok1TinyBackend
        elif backend == "grok1":
            key = (backend,)
            factory = Grok1FullBackend
        elif backend == "hf":
            d = driver or os.environ.get("STOPSIGNS_HF_DRIVER", "distilgpt2")
            c = checker or os.environ.get("STOPSIGNS_HF_CHECKER", "gpt2")
            key = (backend, d, c)
            factory = lambda: HFBackend(d, c)  # noqa: E731
        else:
            raise ValueError(f"unknown backend {backend!r}; use one of {BACKENDS}")
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    def loaded(self) -> list:
        return [b.describe() for b in self._cache.values()]


BACKENDS = ("grok1-tiny", "grok1", "hf")


def backend_catalog() -> list:
    return [
        {"name": "grok1-tiny", "status": "tested (CPU, CI)",
         "summary": "Tiny random-weight Grok-1 (real architecture and tokenizer) on CPU. "
                    "No sign-in, no download, no GPU. Text is gibberish; the mechanics are real."},
        _grok1_full_info() | {"summary": "Full-size Grok-1 from your own checkpoint. UNTESTED."},
        {"name": "hf", "status": "tested",
         "summary": "Any Hugging Face driver/checker pair sharing a tokenizer, e.g. distilgpt2 -> "
                    "gpt2-large. Needs the [hf] extra and downloads the models from "
                    "huggingface.co on first use.",
         "defaults": {"driver": os.environ.get("STOPSIGNS_HF_DRIVER", "distilgpt2"),
                      "checker": os.environ.get("STOPSIGNS_HF_CHECKER", "gpt2")}},
    ]
