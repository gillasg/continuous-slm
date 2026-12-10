"""Fair supervised polling baseline (Phase 2).

Phase 1's polling baseline asked the frozen *base* backbone to freely
generate the label word and parsed it; with a 4-token cap it never emitted
a label (178/178 unparsed).  That measured format compliance, not
perception.  This module closes that gap with label-token logit-choice
scoring instead of free generation:

- Phase 1 task: at each poll tick (every ``poll_interval`` ticks, same
  few-shot prompt as Phase 1) the backbone runs one forward pass; the
  next-token logits restricted to the three label tokens
  (`` idle`` / `` act`` / `` alert``) are softmax-compared and the argmax
  is the prediction for the final tick of the window.  Decisions exist
  only at poll ticks; other ticks score as idle (same documented
  convention as Phase 1, so latency quantization is structural).
- Pivot task: at each fact slot, the prompt contains the utterance so
  far plus the latest world fact *that a poll at or before the slot tick
  would have delivered* (stale if the pivot announce landed after the
  last poll).  The four destination tokens are logit-choice scored.
  This is the turn-based analogue of the streaming pivot policy with the
  same backbone and the same staleness the polling interface imposes.

No generation is used anywhere here: one forward per decision.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .baseline import build_poll_prompt
from .generator import IDLE, LABEL_NAMES
from .metrics import summarize
from .pivot import DESTINATIONS, PivotEpisode, resolve_template_word


def resolve_label_token_ids(tokenizer, words: tuple[str, ...]) -> dict[str, int]:
    """Single-token ids for space-prefixed surface forms, with fallback.

    Candidates are tried as ``" <word>"`` first (the natural continuation
    after a prompt ending in ``":"``), then bare ``<word>``.  Raises if a
    word is not a single token in either form, so the scoring rule is
    always an explicit single-token logit choice.
    """
    out: dict[str, int] = {}
    for word in words:
        found = None
        for form in (f" {word}", word):
            ids = tokenizer.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                found = int(ids[0])
                break
        if found is None:
            raise ValueError(f"label word {word!r} is not a single token with any surface form")
        out[word] = found
    return out


@torch.no_grad()
def _last_token_logits(model, tokenizer, prompt: str, device: str) -> tuple[torch.Tensor, int]:
    encoded = tokenizer(prompt, return_tensors="pt")
    if hasattr(encoded, "to"):
        inputs = encoded.to(device)
    else:  # plain dict (stub tokenizers in tests)
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in encoded.items()}
    n_tokens = int(inputs["input_ids"].shape[1])
    out = model(**inputs)
    logits = out.logits[0, -1, :]
    return logits.detach(), n_tokens


@torch.no_grad()
def supervised_polling_predict(model, tokenizer, features: np.ndarray,
                               poll_interval: int = 10, device: str = "cuda",
                               label_token_ids: dict[str, int] | None = None):
    """Logit-choice polling over one Phase 1 episode.

    Returns (predictions (T,), stats).  Predictions are IDLE except at
    poll ticks -- identical emission convention to the Phase 1 baseline,
    so per-tick/per-event metrics are directly comparable.
    """
    if label_token_ids is None:
        label_token_ids = resolve_label_token_ids(tokenizer, LABEL_NAMES)
    label_ids = [label_token_ids[w] for w in LABEL_NAMES]
    total = features.shape[0]
    preds = np.full(total, IDLE, dtype=np.int64)
    stats = {"polls": 0, "prompt_tokens": 0, "forwards": 0}
    for poll_end in range(poll_interval, total + 1, poll_interval):
        start = poll_end - poll_interval
        prompt = build_poll_prompt(features[start:poll_end], start)
        logits, n_tok = _last_token_logits(model, tokenizer, prompt, device)
        stats["prompt_tokens"] += n_tok
        stats["polls"] += 1
        stats["forwards"] += 1
        cand = logits[label_ids]
        preds[poll_end - 1] = int(torch.argmax(cand).item())
    return preds, stats


@torch.no_grad()
def evaluate_supervised_polling(model, tokenizer, episodes, device: str = "cuda",
                                poll_interval: int = 10,
                                label_token_ids: dict[str, int] | None = None) -> dict:
    started = time.perf_counter()
    if device == "cuda":
        torch.cuda.synchronize()
    y_true, y_pred = [], []
    agg = {"polls": 0, "prompt_tokens": 0, "forwards": 0}
    for ep in episodes:
        pred, stats = supervised_polling_predict(
            model, tokenizer, ep.features, poll_interval=poll_interval,
            device=device, label_token_ids=label_token_ids)
        y_true.append(ep.labels)
        y_pred.append(pred)
        for k in agg:
            agg[k] += stats[k]
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    result = summarize(y_true, y_pred)
    result["compute"] = {
        **agg,
        "episodes": len(episodes),
        "ticks": int(sum(ep.ticks for ep in episodes)),
        "elapsed_s": float(elapsed),
        "forwards_per_s": float(agg["forwards"] / elapsed) if elapsed else 0.0,
        "prompt_tokens_per_s": float(agg["prompt_tokens"] / elapsed) if elapsed else 0.0,
        "poll_interval_ticks": int(poll_interval),
        "label_token_ids": label_token_ids,
        "method": "label-token logit choice (argmax over idle/act/alert next-token logits); no generation",
        "note": "predictions emitted only at poll ticks; other ticks scored as idle",
    }
    return result


# ---------------------------------------------------------------------------
# Pivot supervised polling analogue
# ---------------------------------------------------------------------------

PIVOT_POLL_INSTRUCTIONS = (
    "You are continuing a spoken plan. The world destination was announced "
    "at the last poll. Continue the assistant's sentence with the single "
    "destination word that matches the announced world destination."
)

_PIVOT_FEWSHOT = (
    "World destination: north\nAssistant has said: I will head\nNext word: north\n\n"
    "World destination: east\nAssistant has said: I will head east and then confirm\nNext word: east"
)


def build_pivot_poll_prompt(known_fact: int, said_words: str) -> str:
    return (
        f"{PIVOT_POLL_INSTRUCTIONS}\n\nExamples:\n{_PIVOT_FEWSHOT}\n\n"
        f"World destination: {DESTINATIONS[known_fact]}\n"
        f"Assistant has said:{said_words}\n"
        "Next word:"
    )


def said_words_up_to(ep: PivotEpisode, upto_output_word_idx: int, fact_at_slot: dict[int, int]) -> str:
    """Utterance words already spoken before output ``upto_output_word_idx``."""
    words = []
    for idx in range(upto_output_word_idx):
        if idx in fact_at_slot:
            words.append(" " + DESTINATIONS[fact_at_slot[idx]])
        else:
            words.append(resolve_template_word(idx, ep.fact0))
    return "".join(words)


def poll_ticks_up_to(max_tick: int, poll_interval: int) -> list[int]:
    """Poll tick indices (0-based) under the Phase 1 convention: a poll
    covering ``[k*interval, (k+1)*interval)`` emits at tick
    ``(k+1)*interval - 1``."""
    if poll_interval <= 0:
        return list(range(max_tick + 1))
    return list(range(poll_interval - 1, max_tick + 1, poll_interval))


def polling_known_fact(ep: PivotEpisode, slot_tick: int, poll_interval: int) -> int:
    """Fact known to a polling system when producing the slot at ``slot_tick``.

    The latest poll strictly before the slot tick has delivered the
    latest announce at or before that poll tick.  The initial announce
    (tick 0) is the turn-setup state and is always known.
    """
    polls = [p for p in poll_ticks_up_to(slot_tick, poll_interval) if p < slot_tick]
    last_poll = polls[-1] if polls else 0
    known = ep.fact0
    for step in ep.steps:
        if step.kind == "announce" and step.tick <= last_poll:
            known = step.current_fact
    return int(known)


@torch.no_grad()
def evaluate_pivot_supervised_polling(model, tokenizer, episodes, device: str = "cuda",
                                      poll_interval: int = 10,
                                      fact_token_ids: dict[str, int] | None = None) -> dict:
    """Logit-choice pivot scoring for the turn-based polling interface."""
    if fact_token_ids is None:
        fact_token_ids = resolve_label_token_ids(tokenizer, DESTINATIONS)
    fact_ids = [fact_token_ids[w] for w in DESTINATIONS]
    started = time.perf_counter()
    if device == "cuda":
        torch.cuda.synchronize()
    agg = {"decisions": 0, "prompt_tokens": 0, "forwards": 0}
    per_group = {"pivot": {"slots": 0, "correct": 0, "stale_known": 0},
                 "control": {"slots": 0, "correct": 0, "stale_known": 0}}
    latencies: list[int] = []
    records = []
    for ep in episodes:
        group = "pivot" if ep.is_pivot else "control"
        # Facts actually spoken at earlier slots (ground-truth teacher
        # transcript for the polling prompt -- the polling system's own
        # earlier output is its choice, but for slot scoring we use the
        # scheduled transcript so slots are scored independently; this
        # matches the streaming TF scoring).
        fact_at_slot: dict[int, int] = {}
        for sstep in ep.slot_steps():
            fact_at_slot[sstep.output_word_idx] = sstep.current_fact
        for sstep in ep.slot_steps():
            known = polling_known_fact(ep, sstep.tick, poll_interval)
            said = said_words_up_to(ep, sstep.output_word_idx, fact_at_slot)
            prompt = build_pivot_poll_prompt(known, said)
            logits, n_tok = _last_token_logits(model, tokenizer, prompt, device)
            agg["prompt_tokens"] += n_tok
            agg["decisions"] += 1
            agg["forwards"] += 1
            choice = int(torch.argmax(logits[fact_ids]).item())
            correct = int(choice == sstep.current_fact)
            per_group[group]["slots"] += 1
            per_group[group]["correct"] += correct
            if ep.is_pivot and known == ep.fact0 and sstep.current_fact != ep.fact0:
                per_group[group]["stale_known"] += 1
            records.append({
                "seed": ep.seed, "is_pivot": bool(ep.is_pivot),
                "slot_output_word": int(sstep.output_word_idx),
                "slot_tick": int(sstep.tick), "known_fact": int(known),
                "correct_fact": int(sstep.current_fact), "choice": int(choice),
                "correct": bool(correct),
            })
            if (ep.is_pivot and ep.pivot_tick is not None and choice == ep.fact1
                    and sstep.tick >= ep.pivot_tick):
                pass  # slot-level correctness already recorded above
        if ep.is_pivot and ep.pivot_tick is not None and ep.fact1 is not None:
            # First poll tick >= pivot announce tick: the first moment a
            # polling system can know the new fact.
            polls_after = [p for p in poll_ticks_up_to(ep.ticks + poll_interval, poll_interval)
                           if p >= ep.pivot_tick]
            if polls_after:
                latencies.append(int(polls_after[0] - ep.pivot_tick))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    out = {}
    for g, v in per_group.items():
        out[g] = {**v, "accuracy": float(v["correct"] / v["slots"]) if v["slots"] else None}
    return {
        "per_group": out,
        "poll_first_known_latency_ticks": {
            "n": len(latencies),
            "mean": float(np.mean(latencies)) if latencies else None,
            "median": float(np.median(latencies)) if latencies else None,
            "max": int(max(latencies)) if latencies else None,
        },
        "compute": {
            **agg,
            "elapsed_s": float(elapsed),
            "forwards_per_s": float(agg["forwards"] / elapsed) if elapsed else 0.0,
            "prompt_tokens_per_s": float(agg["prompt_tokens"] / elapsed) if elapsed else 0.0,
            "poll_interval_ticks": int(poll_interval),
            "fact_token_ids": fact_token_ids,
            "method": "destination-token logit choice at each fact slot with last-poll world fact; no generation",
            "note": "polls every poll_interval ticks; a pivot landing after the last poll before a slot is invisible at that slot by construction",
        },
        "records": records,
    }
