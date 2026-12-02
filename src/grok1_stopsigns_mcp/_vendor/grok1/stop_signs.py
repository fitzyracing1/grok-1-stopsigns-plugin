# Copyright 2026 fitzyracing1.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stop-sign speculative decoding for Grok-1 ("walk" vs "drive").

Ported from https://github.com/fitzyracing1/stopsigns (MIT) to Grok-1's JAX/Haiku model.

* ``walk``  - plain greedy decoding: one checker (big model) forward pass per new token.
* ``drive`` - a small *driver* model with the same architecture and the same tokenizer
  (``tokenizer.model``) drafts tokens until a *stop sign* policy fires; the *checker*
  (Grok-1) then verifies the whole draft in ONE forward pass. Every drafted token that
  matches the checker's own greedy choice is kept; at the first mismatch the checker's
  token is used instead, and if the whole draft is accepted the checker adds one bonus
  token. Because every kept token is the checker's greedy argmax, the output is identical
  to ``walk`` token for token (lossless).

Stop-sign policies (same spellings as fitzyracing1/stopsigns):
  ``every:N``        stop after N drafted tokens
  ``sentence[:M]``   stop at a token containing . ? ! ; :  (or after M tokens, default 16)
  ``conf:T``         stop when the driver's top probability drops below T (max 16 tokens)
  combos like ``sentence,conf:0.5,every:8`` stop when any part fires.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from model import LanguageModelConfig, QuantizedWeight8bit, TransformerConfig

GROK1_VOCAB_SIZE = 128 * 1024
GROK1_PAD_TOKEN = 0
GROK1_EOS_TOKEN = 2


# --------------------------------------------------------------------------------------
# Stop-sign policies
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DraftContext:
    """State of the current draft at the token that was just appended."""

    token_id: int
    token_text: str
    confidence: float
    draft_len: int
    draft_ids: tuple


class StopSignPolicy(Protocol):
    def should_stop(self, ctx: DraftContext) -> bool:
        ...


@dataclass
class EveryN:
    """Stop sign every ``n`` drafted tokens (classic fixed-length speculation)."""

    n: int = 5

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be >= 1")

    def should_stop(self, ctx: DraftContext) -> bool:
        return ctx.draft_len >= self.n


@dataclass
class SentenceBoundary:
    """Stop at a token that looks like the end of a sentence or clause."""

    punct: str = ".?!;:"
    max_draft: int = 16

    def __post_init__(self) -> None:
        if self.max_draft < 1:
            raise ValueError("max_draft must be >= 1")

    def should_stop(self, ctx: DraftContext) -> bool:
        if ctx.draft_len >= self.max_draft:
            return True
        return any(ch in ctx.token_text for ch in self.punct)


@dataclass
class LowConfidence:
    """Stop when the driver's chosen token is below ``threshold`` probability."""

    threshold: float = 0.5
    max_draft: int = 16

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if self.max_draft < 1:
            raise ValueError("max_draft must be >= 1")

    def should_stop(self, ctx: DraftContext) -> bool:
        if ctx.draft_len >= self.max_draft:
            return True
        return ctx.confidence < self.threshold


@dataclass
class AnyOf:
    """Stop as soon as any of the wrapped policies would stop."""

    policies: Sequence[StopSignPolicy] = field(default_factory=list)

    def should_stop(self, ctx: DraftContext) -> bool:
        return any(p.should_stop(ctx) for p in self.policies)


def parse_policy(spec: str) -> StopSignPolicy:
    """Parse ``every:5``, ``sentence``, ``sentence:12``, ``conf:0.4`` or a comma combo."""
    spec = spec.strip()
    if not spec:
        raise ValueError("empty policy")
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    policies = [_parse_one(p) for p in parts]
    return policies[0] if len(policies) == 1 else AnyOf(policies)


def _parse_one(spec: str) -> StopSignPolicy:
    name, _, arg = spec.partition(":")
    name, arg = name.strip().lower(), arg.strip()
    if name in {"every", "every-n", "everyn", "n"}:
        return EveryN(int(arg) if arg else 5)
    if name in {"sentence", "punct", "boundary"}:
        return SentenceBoundary(max_draft=int(arg)) if arg else SentenceBoundary()
    if name in {"conf", "confidence", "low", "lowconf", "low-confidence"}:
        return LowConfidence(float(arg) if arg else 0.5)
    raise ValueError(f"unknown stop-sign policy {spec!r}")


# --------------------------------------------------------------------------------------
# Grok-1 greedy oracle (works for the full model and for tiny configs)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    token_id: int
    confidence: float


class GrokGreedyLM:
    """A Grok-1 ``LanguageModel`` wrapped as a greedy next-token oracle.

    Each call to :meth:`logits` is ONE forward pass of the model over the whole context
    (right-padded to a fixed ``pad_len`` so XLA compiles once). Grok-1 attention is causal
    and right padding is masked, so the logits at real positions do not depend on padding.
    ``forward_count`` counts forward passes, which is what stop signs save on the checker.

    The pad token is never chosen (it would be masked as padding by Grok-1 itself).
    """

    def __init__(
        self,
        config: LanguageModelConfig,
        params: Any,
        mesh: Mesh,
        pad_len: int,
        decode: Optional[Callable[[int], str]] = None,
        banned_tokens: Sequence[int] = (GROK1_PAD_TOKEN,),
    ):
        self.config = config
        self.params = params
        self.mesh = mesh
        self.pad_len = pad_len
        self.decode = decode
        self.forward_count = 0
        banned = np.zeros((config.vocab_size,), dtype=bool)
        banned[list(banned_tokens)] = True
        self._banned = jnp.asarray(banned)

        def fwd(tokens):
            return config.make(mesh=mesh)(tokens).logits

        apply = hk.without_apply_rng(hk.transform(fwd)).apply

        def logits_fn(params, tokens):
            logits = apply(params, tokens)[0].astype(jnp.float32)  # [T, V]
            logits = jnp.where(self._banned[None, :], -jnp.inf, logits)
            probs = jax.nn.softmax(logits, axis=-1)
            return jnp.argmax(logits, axis=-1), jnp.max(probs, axis=-1)

        self._fn = jax.jit(logits_fn)

    def _run(self, ids: Sequence[int]):
        if len(ids) > self.pad_len:
            raise ValueError(f"context of {len(ids)} tokens exceeds pad_len={self.pad_len}")
        tokens = np.zeros((1, self.pad_len), dtype=np.int32)
        tokens[0, : len(ids)] = np.asarray(ids, dtype=np.int32)
        self.forward_count += 1
        with self.mesh:
            argmax, conf = self._fn(self.params, tokens)
        return np.asarray(argmax), np.asarray(conf)

    def greedy_token(self, ids: Sequence[int]) -> Choice:
        argmax, conf = self._run(ids)
        i = len(ids) - 1
        return Choice(int(argmax[i]), float(conf[i]))

    def greedy_verify(self, ids: Sequence[int], draft: Sequence[int]) -> list:
        """One forward pass over ``ids + draft``; return the greedy token after each prefix.

        Returns ``len(draft) + 1`` tokens: position ``i`` is the checker's choice after
        ``ids + draft[:i]``.
        """
        argmax, _ = self._run(list(ids) + list(draft))
        start = len(ids) - 1
        return [int(t) for t in argmax[start : start + len(draft) + 1]]


# --------------------------------------------------------------------------------------
# Walk and drive
# --------------------------------------------------------------------------------------


@dataclass
class DecodeResult:
    token_ids: list
    prompt_ids: list
    checker_forwards: int
    driver_forwards: int
    accepted_draft: int
    rejected_draft: int
    bonus_tokens: int
    stop_signs: int
    elapsed_s: float

    @property
    def new_token_ids(self) -> list:
        return self.token_ids[len(self.prompt_ids) :]


def walk(model, prompt_ids, *, max_new_tokens: int, eos_id: Optional[int] = None) -> DecodeResult:
    """Greedy decode with the checker on every token (walking)."""
    if max_new_tokens < 1 or not prompt_ids:
        raise ValueError("need max_new_tokens >= 1 and a non-empty prompt")
    prompt = list(prompt_ids)
    ids = list(prompt)
    c0 = model.forward_count
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        tok = model.greedy_token(ids).token_id
        ids.append(tok)
        if eos_id is not None and tok == eos_id:
            break
    return DecodeResult(ids, prompt, model.forward_count - c0, 0, 0, 0, 0, 0,
                        time.perf_counter() - t0)


def drive(
    driver,
    checker,
    prompt_ids,
    *,
    max_new_tokens: int,
    policy: Optional[StopSignPolicy] = None,
    eos_id: Optional[int] = None,
) -> DecodeResult:
    """Draft with the driver, verify with the checker at stop signs (driving).

    The checker is greedy, so the output equals ``walk(checker, ...)`` token for token.
    """
    if max_new_tokens < 1 or not prompt_ids:
        raise ValueError("need max_new_tokens >= 1 and a non-empty prompt")
    policy = policy or EveryN(5)
    decode = getattr(checker, "decode", None) or getattr(driver, "decode", None)
    prompt = list(prompt_ids)
    ids = list(prompt)
    d0, c0 = driver.forward_count, checker.forward_count
    accepted = rejected = bonus = stops = 0
    t0 = time.perf_counter()

    def n_new():
        return len(ids) - len(prompt)

    while n_new() < max_new_tokens:
        remaining = max_new_tokens - n_new()
        draft: list = []
        prefix = list(ids)
        while len(draft) < remaining:
            choice = driver.greedy_token(prefix)
            draft.append(choice.token_id)
            prefix.append(choice.token_id)
            ctx = DraftContext(
                token_id=choice.token_id,
                token_text=decode(choice.token_id) if decode else "",
                confidence=choice.confidence,
                draft_len=len(draft),
                draft_ids=tuple(draft),
            )
            if policy.should_stop(ctx) or (eos_id is not None and choice.token_id == eos_id):
                break

        stops += 1
        proposed = checker.greedy_verify(ids, draft)
        assert len(proposed) == len(draft) + 1
        done = False
        for i, drafted in enumerate(draft):
            if proposed[i] == drafted:
                ids.append(drafted)
                accepted += 1
                if (eos_id is not None and drafted == eos_id) or n_new() >= max_new_tokens:
                    done = True
                    break
            else:
                ids.append(proposed[i])
                rejected += 1
                if (eos_id is not None and proposed[i] == eos_id) or n_new() >= max_new_tokens:
                    done = True
                break
        else:
            if n_new() < max_new_tokens:
                ids.append(proposed[len(draft)])
                bonus += 1
                if eos_id is not None and ids[-1] == eos_id:
                    done = True
        if done:
            break

    return DecodeResult(ids, prompt, checker.forward_count - c0, driver.forward_count - d0,
                        accepted, rejected, bonus, stops, time.perf_counter() - t0)


# --------------------------------------------------------------------------------------
# Tiny same-architecture configs and random weights (for CPU tests)
# --------------------------------------------------------------------------------------


def grok1_config(**transformer_overrides) -> LanguageModelConfig:
    """The full Grok-1 config from run.py; pass overrides to shrink it."""
    t = dict(
        emb_size=48 * 128,
        widening_factor=8,
        key_size=128,
        num_q_heads=48,
        num_kv_heads=8,
        num_layers=64,
        attn_output_multiplier=0.08838834764831845,
        shard_activations=True,
        num_experts=8,
        num_selected_experts=2,
        data_axis="data",
        model_axis="model",
    )
    t.update(transformer_overrides)
    return LanguageModelConfig(
        vocab_size=GROK1_VOCAB_SIZE,
        pad_token=GROK1_PAD_TOKEN,
        eos_token=GROK1_EOS_TOKEN,
        sequence_len=8192,
        embedding_init_scale=1.0,
        output_multiplier_scale=0.5773502691896257,
        embedding_multiplier_scale=78.38367176906169,
        model=TransformerConfig(**t),
    )


def tiny_grok1_config(num_layers: int = 4, num_q_heads: int = 4, num_kv_heads: int = 2,
                      key_size: int = 16, fprop_dtype=jnp.float32) -> LanguageModelConfig:
    """Grok-1's architecture (8-expert top-2 MoE, GQA, RoPE, 131072-token vocab) shrunk.

    ``fprop_dtype`` defaults to float32 because XLA:CPU in jax 0.4.25 cannot run Grok-1's
    bfloat16 attention einsums ("unsupported operand type BF16 in op dot"). Full-size GPU
    runs keep Grok-1's bfloat16.
    """
    cfg = grok1_config(
        emb_size=num_q_heads * key_size,
        key_size=key_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_layers=num_layers,
        attn_output_multiplier=1.0 / np.sqrt(key_size),
    )
    cfg.fprop_dtype = fprop_dtype
    return cfg


def cpu_mesh() -> Mesh:
    """A 1x1 ("data", "model") mesh so Grok-1's shard_map code runs on one device."""
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("data", "model"))


def random_params(config: LanguageModelConfig, mesh: Mesh, seed: int = 0,
                  layer_scale: float = 1.0, final_norm_scale: float = 60.0):
    """Random weights in Grok-1's checkpoint layout (MoE experts as int8 + scales).

    Embeddings get a per-dimension std of ``1 / embedding_multiplier_scale`` so the scaled
    input embedding has unit RMS (otherwise the residual stream is all embedding and the
    model just repeats its input). ``final_norm_scale`` sharpens the tied output logits so
    the driver's confidence is meaningful. ``layer_scale`` multiplies each decoder layer's
    post-norms by ``layer_scale ** layer_index`` (1.0 = all layers equal).
    """
    config = dataclasses.replace(config)
    config.initialize()
    fwd = hk.transform(lambda t: config.make(mesh=mesh)(t).logits)
    with mesh:
        shapes = jax.eval_shape(fwd.init, jax.random.PRNGKey(0), jnp.zeros((1, 8), jnp.int32))
    rng = np.random.default_rng(seed)

    def make(path, sds):
        keys = [str(getattr(k, "key", k)) for k in path]
        name = "/".join(keys)
        shape = sds.shape
        if keys[0] == "language_model/rms_norm":
            return jnp.full(shape, final_norm_scale, jnp.float32)
        if keys[-1] in ("scale", "offset") or "rms_norm" in name or "layer_norm" in name:
            factor = 1.0
            if "decoder_layer_" in name and keys[0].split("/")[-1] in ("rms_norm_1", "rms_norm_3"):
                idx = int(name.split("decoder_layer_")[1].split("/")[0])
                factor = layer_scale ** idx
            return jnp.full(shape, factor, jnp.float32)
        if keys[-1] == "embeddings":
            std = 1.0 / config.embedding_multiplier_scale
            return jnp.asarray(rng.normal(0, std, shape).astype(np.float32))
        if keys[-1] == "b":
            return jnp.zeros(shape, jnp.float32)
        fan_in = shape[-2]
        if "/moe/" in name and keys[-1] == "w":
            w = rng.integers(-127, 128, shape).astype(np.int8)
            s = np.full(shape[:-2] + (1, shape[-1]), 1.0 / (127 * np.sqrt(fan_in / 3)),
                        np.float32)
            return QuantizedWeight8bit(jnp.asarray(w), jnp.asarray(s, jnp.bfloat16))
        return jnp.asarray(rng.normal(0, 1.0 / np.sqrt(fan_in), shape).astype(np.float32))

    return jax.tree_util.tree_map_with_path(make, shapes)


def truncate_params(params, num_layers: int):
    """Keep the embeddings, final norm and the first ``num_layers`` decoder layers.

    This turns a checker's weights into a same-architecture, same-tokenizer driver
    (a "layer-skip" / self-speculative draft model) without any training.
    """
    out = {}
    for k, v in params.items():
        if "decoder_layer_" in k:
            idx = int(k.split("decoder_layer_")[1].split("/")[0])
            if idx >= num_layers:
                continue
        out[k] = v
    return out


def stop_sign_generate(driver: GrokGreedyLM, checker: GrokGreedyLM, tokenizer, prompt: str,
                       max_new_tokens: int, policy: str = "every:4"):
    """Text in, text out: drive Grok-1 with stop signs (greedy, lossless)."""
    ids = tokenizer.encode(prompt)
    res = drive(driver, checker, ids, max_new_tokens=max_new_tokens,
                policy=parse_policy(policy), eos_id=GROK1_EOS_TOKEN)
    return tokenizer.decode(res.new_token_ids), res
