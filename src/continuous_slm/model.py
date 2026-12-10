"""Continuous-stream arm: frozen SLM backbone + sensory projector + head.

Architecture (Phase 1, per tick):

    sensory vector x_t (8-dim)
      -> SensoryProjector MLP -> continuous embedding (d_model)
      -> ADDED to a learned tick-token embedding e_tick
      -> frozen Qwen3 backbone (one tick position per step, bounded KV)
      -> last hidden state at the tick position
      -> ClassificationHead MLP -> idle / act / alert logits

The backbone is frozen in the head-only arm. The only trainable parts are
the projector, the tick embedding, and the head (plus optional rank-8 LoRA
adapters on the backbone in the conditional LoRA arm). There are no
chat/text prompts anywhere in this arm: one tick = one sequence position.

Bounded state: at streaming inference the KV cache is trimmed to
``sink`` initial tick positions plus the most recent ``window`` positions
(StreamingLLM-style sink + rolling window). ``window=None`` keeps the
whole episode (episodes are <=100 ticks, so this is the no-eviction
reference condition, not an unbounded serving claim).

Phase 2 backbone note (Qwen3.5): 18 of 24 layers are linear-attention
(gated delta rule) layers whose cache state is a fixed-size recurrent /
conv state, not a position KV list; only the 6 full-attention layers
carry keys/values.  ``trim_cache`` therefore trims keys/values where
they exist (full-attention layers) and leaves the fixed-size recurrent
states intact -- bounded state for the hybrid trunk is "rolling KV cap
on full-attention layers + fixed-size recurrent state per linear
layer", and reports must say so rather than claim a pure KV cap.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .generator import FEATURE_DIM

NUM_LABELS = 3
DEFAULT_SINK = 4


class SensoryProjector(nn.Module):
    """Lightweight learned MLP: sensory feature vector -> d_model embedding."""

    def __init__(self, feature_dim: int = FEATURE_DIM, d_model: int = 1024,
                 hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        # Small last-layer init keeps initial tick embeddings close to the
        # bare tick embedding, which stabilises early training.
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassificationHead(nn.Module):
    """Linear/MLP head from the last hidden state to per-tick logits."""

    def __init__(self, d_model: int, num_labels: int = NUM_LABELS,
                 hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


def _inner_model(backbone: nn.Module) -> nn.Module:
    """Return the text transformer trunk for a ForCausalLM or a bare trunk.

    Handles plain models and PEFT-wrapped models
    (``PeftModel.base_model.model`` is the ForCausalLM, whose ``.model``
    is the trunk; older PEFT layouts are probed defensively).  For
    multimodal conditional-generation wrappers (Qwen3.5
    ``ForConditionalGeneration``) the text trunk lives at
    ``.model.language_model``.
    """
    model = backbone
    for _ in range(5):
        if hasattr(model, "base_model") and hasattr(model, "get_base_model"):
            try:
                model = model.get_base_model()
                continue
            except Exception:
                pass
        inner = getattr(model, "model", None)
        if inner is not None:
            lang = getattr(inner, "language_model", None)
            if lang is not None and hasattr(lang, "embed_tokens"):
                return lang
            if hasattr(inner, "embed_tokens"):
                return inner
        lang = getattr(model, "language_model", None)
        if lang is not None and hasattr(lang, "embed_tokens"):
            return lang
        if hasattr(model, "embed_tokens"):
            return model
        break
    return model


def resolve_lm_head(backbone: nn.Module) -> nn.Module | None:
    """Find the LM head module on an outer/backbone object, if present.

    Qwen3_5ForCausalLM exposes ``lm_head`` at the outer level; a bare
    text trunk (tiny smoke backbone) has none and callers fall back to
    the tied embedding matrix via :meth:`StreamingSLM.lm_logits`.
    """
    model = backbone
    for _ in range(5):
        head = getattr(model, "lm_head", None)
        if head is not None:
            return head
        if hasattr(model, "base_model") and hasattr(model, "get_base_model"):
            try:
                model = model.get_base_model()
                continue
            except Exception:
                break
        inner = getattr(model, "model", None)
        if inner is None or inner is model:
            break
        model = inner
    return None


def trim_cache(cache, sink: int = DEFAULT_SINK, window: int | None = None):
    """Trim a KV cache to sink + most-recent-window positions (in place
    where the cache type allows, and returned for convenience).

    Supports transformers v5 ``DynamicCache`` (``.layers[i].keys/values``,
    seq dim = 2), v4 ``DynamicCache`` (``key_cache``/``value_cache`` lists),
    and legacy tuple-of-tuples caches. ``window`` counts total retained
    positions including the sink tokens. No-op if already within window.
    """
    if cache is None or window is None:
        return cache
    keep_tail = max(window - sink, 0)

    def _trim_tensor(t: torch.Tensor) -> torch.Tensor:
        total = t.shape[2]
        if total <= window:
            return t
        if keep_tail == 0:
            return t[:, :, :sink, :]
        return torch.cat([t[:, :, :sink, :], t[:, :, total - keep_tail:, :]], dim=2)

    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = _trim_tensor(layer.keys)
                layer.values = _trim_tensor(layer.values)
        return cache
    key_cache = getattr(cache, "key_cache", None)
    if key_cache is not None:
        cache.key_cache = [_trim_tensor(k) for k in cache.key_cache]
        cache.value_cache = [_trim_tensor(v) for v in cache.value_cache]
        return cache
    if isinstance(cache, tuple):
        return tuple((_trim_tensor(k), _trim_tensor(v)) for k, v in cache)
    return cache


class StreamingSLM(nn.Module):
    """Frozen backbone + sensory projector + tick embedding + head."""

    def __init__(self, backbone: nn.Module, feature_dim: int = FEATURE_DIM,
                 hidden_dim: int = 256, num_labels: int = NUM_LABELS):
        super().__init__()
        self.backbone_outer = backbone
        self.feature_dim = feature_dim
        self.num_labels = num_labels
        self._refresh_inner()
        self.projector = SensoryProjector(feature_dim, self.d_model, hidden_dim)
        self.head = ClassificationHead(self.d_model, num_labels, hidden_dim)
        # The (single) tick-token embedding: one learned vector occupying
        # the tick position; the sensory projection is added to it.
        self.tick_embedding = nn.Parameter(torch.empty(self.d_model))
        nn.init.normal_(self.tick_embedding, std=0.02)

    # -- backbone plumbing -------------------------------------------------
    def _refresh_inner(self) -> None:
        self._inner = _inner_model(self.backbone_outer)
        cfg = self._inner.config
        self.d_model = int(getattr(cfg, "hidden_size", 0) or cfg.text_config.hidden_size)
        for p in self.backbone_outer.parameters():
            p.requires_grad_(False)

    def refresh_after_peft(self) -> None:
        """Re-derive the trunk after wrapping the backbone with PEFT.
        LoRA parameters (the only trainable backbone params) stay trainable."""
        self._refresh_inner()
        for name, p in self.base_model_named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)

    def base_model_named_parameters(self):
        return self.backbone_outer.named_parameters()

    def trainable_parameters(self):
        params = list(self.projector.parameters()) + list(self.head.parameters())
        params.append(self.tick_embedding)
        params += [p for n, p in self.backbone_outer.named_parameters()
                   if p.requires_grad]
        return params

    # -- forward paths ------------------------------------------------------
    def embed_ticks(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, F) sensory features -> (B, T, d_model) input embeddings.
        Cast to the backbone embedding dtype (backbone may run in fp16
        while projector/head stay fp32)."""
        emb_dtype = self.tick_embedding.dtype
        embed_weight = getattr(self._inner, "embed_tokens", None)
        if embed_weight is not None:
            emb_dtype = embed_weight.weight.dtype
        return (self.tick_embedding + self.projector(x.float())).to(emb_dtype)

    def _apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden.float())

    def lm_head_module(self):
        """LM head of the outer backbone (None for a bare tiny trunk)."""
        head = resolve_lm_head(self.backbone_outer)
        if head is None:
            head = resolve_lm_head(self._inner)
        return head

    def lm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Next-token logits from trunk hidden states (..., d_model).

        Uses the backbone ``lm_head`` when present; falls back to the
        tied embedding matrix for bare trunks (tiny smoke backbone).
        Hidden states are cast to the head weight dtype (callers often
        pass fp32-normalized hiddens while the backbone runs in fp16).
        """
        head = self.lm_head_module()
        if head is not None:
            return head(hidden.to(head.weight.dtype))
        embed = getattr(self._inner, "embed_tokens", None)
        if embed is None:
            raise RuntimeError("no lm_head and no embed_tokens to tie to")
        return torch.nn.functional.linear(hidden.to(embed.weight.dtype), embed.weight)

    def token_embeds(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embedding lookup for real token ids through the trunk embedder."""
        embed = getattr(self._inner, "embed_tokens", None)
        if embed is None:
            raise RuntimeError("backbone trunk has no embed_tokens")
        return embed(token_ids)

    def step_embeds(self, inputs_embeds: torch.Tensor, cache, position: int,
                    window: int | None = None, sink: int = DEFAULT_SINK):
        """One streaming tick from a pre-built embedding (B,1,d) or (1,d).

        Returns (hidden_last (B,d) or (d,), cache).  This is the full-duplex
        primitive: callers feed either a sensory-projector embedding
        (world tick) or a real token embedding (generation tick) per tick.
        """
        if inputs_embeds.dim() == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        position_ids = torch.tensor([[position]], device=inputs_embeds.device, dtype=torch.long)
        out = self._trunk_forward(inputs_embeds, cache=cache,
                                  position_ids=position_ids, use_cache=True)
        cache = self._out_cache(out)
        if window is not None:
            cache = trim_cache(cache, sink=sink, window=window)
        hidden = out.last_hidden_state[:, -1, :]
        return (hidden[0] if squeeze else hidden), cache

    def _trunk_forward(self, inputs_embeds, attention_mask=None, cache=None,
                       position_ids=None, use_cache=False):
        kwargs = dict(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                      position_ids=position_ids, use_cache=use_cache)
        try:
            out = self._inner(cache=cache, **kwargs)
        except TypeError:
            out = self._inner(past_key_values=cache, **kwargs)
        return out

    @staticmethod
    def _out_cache(out):
        cache = getattr(out, "cache", None)
        if cache is not None:
            return cache
        return getattr(out, "past_key_values", None)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Full-episode forward (training / batched eval): (B,T,F) -> (B,T,3)."""
        inputs_embeds = self.embed_ticks(x)
        try:
            out = self._trunk_forward(inputs_embeds, attention_mask=attention_mask,
                                      use_cache=False)
        except Exception:
            # Hybrid linear-attention trunks may reject padded attention
            # masks; right-padding sits after real ticks and causal/
            # recurrent layers cannot let it affect earlier positions.
            if attention_mask is None:
                raise
            out = self._trunk_forward(inputs_embeds, attention_mask=None,
                                      use_cache=False)
        return self._apply_head(out.last_hidden_state)

    def step(self, x_t: torch.Tensor, cache, position: int,
             window: int | None = None, sink: int = DEFAULT_SINK):
        """One streaming tick: x_t is (F,) or (B,F). Returns (logits, cache)."""
        single = x_t.dim() == 1
        if single:
            x_t = x_t.unsqueeze(0)
        inputs_embeds = self.embed_ticks(x_t.unsqueeze(1))  # (B,1,d)
        hidden, cache = self.step_embeds(inputs_embeds, cache, position,
                                         window=window, sink=sink)
        logits = self._apply_head(hidden)
        return (logits[0] if single else logits), cache

    def hidden_forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Full-episode trunk hidden states: (B,T,F) -> (B,T,d_model)."""
        inputs_embeds = self.embed_ticks(x)
        try:
            out = self._trunk_forward(inputs_embeds, attention_mask=attention_mask,
                                      use_cache=False)
        except Exception:
            if attention_mask is None:
                raise
            out = self._trunk_forward(inputs_embeds, attention_mask=None, use_cache=False)
        return out.last_hidden_state

    @torch.no_grad()
    def predict_episode(self, features, window: int | None = None,
                        sink: int = DEFAULT_SINK) -> torch.Tensor:
        """Streaming (tick-by-tick, KV-cached) predictions for one episode.
        `features` is a (T,F) array/tensor. Returns (T,) int64 on CPU."""
        was_training = self.training
        self.eval()
        try:
            x = torch.as_tensor(features, dtype=torch.float32)
            cache = None
            preds = []
            for t in range(x.shape[0]):
                logits, cache = self.step(x[t].to(self.tick_embedding.device),
                                          cache, t, window=window, sink=sink)
                preds.append(int(torch.argmax(logits, dim=-1).item()))
            return torch.tensor(preds, dtype=torch.long)
        finally:
            if was_training:
                self.train()


def load_backbone(model_id: str, device: str = "cuda", dtype: str = "float16"):
    """Load a Hugging Face causal LM + tokenizer. Raises on failure so the
    caller can fall back (and document the fallback) explicitly.

    Qwen3.5 checkpoints are ``Qwen3_5ForConditionalGeneration`` on the Hub
    but ``AutoModelForCausalLM`` loads their text trunk as
    ``Qwen3_5ForCausalLM`` (verified on the L4 probe, recorded in the
    Phase 2 report); the multimodal loader is tried as a fallback.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    loaders = []
    try:
        from transformers import AutoModelForImageTextToText
        loaders.append(AutoModelForImageTextToText)
    except Exception:
        pass
    loaders.insert(0, AutoModelForCausalLM)
    model = None
    first_exc: Exception | None = None
    for cls in loaders:
        try:
            model = cls.from_pretrained(
                model_id, dtype=torch_dtype, attn_implementation="sdpa",
            )
            break
        except TypeError:
            try:
                model = cls.from_pretrained(
                    model_id, torch_dtype=torch_dtype, attn_implementation="sdpa",
                )
                break
            except Exception as exc:  # noqa: BLE001 - re-raised below if all fail
                if first_exc is None:
                    first_exc = exc
        except Exception as exc:  # noqa: BLE001
            if first_exc is None:
                first_exc = exc
    if model is None:
        raise first_exc if first_exc is not None else RuntimeError("backbone load failed")
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return model, tokenizer


def apply_rank8_lora(stream_model: StreamingSLM, rank: int = 8):
    """Wrap the backbone with rank-8 LoRA (attention projections only).
    Projector/head/tick embedding are untouched. Returns the model."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(stream_model.backbone_outer, config)
    stream_model.backbone_outer = wrapped
    stream_model.refresh_after_peft()
    return stream_model


# Phase 4 target modules: attention Q/K/V/O plus the MLP projections.
PHASE4_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]


def apply_lora(stream_model: StreamingSLM, rank: int = 16,
               target_modules=None):
    """Wrap the backbone with LoRA of the given rank/targets (Phase 4:
    rank-16 on Q/K/V/O + MLP). Projector/head are untouched."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        target_modules=list(target_modules or PHASE4_LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(stream_model.backbone_outer, config)
    stream_model.backbone_outer = wrapped
    stream_model.refresh_after_peft()
    return stream_model
