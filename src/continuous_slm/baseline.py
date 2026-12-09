"""Turn-based polling baseline (same frozen backbone, text prompts).

Every ``poll_interval`` ticks the ticks since the last poll are rendered
as text lines and appended to a fixed few-shot prompt. The model must
answer with exactly one word -- ``idle``, ``act`` or ``alert`` -- for the
FINAL tick in the window. The decision is only emitted at poll
boundaries, so reaction latency is quantized to the poll interval by
construction. Non-poll ticks receive no prediction and count as ``idle``
in per-tick scoring (documented in the Phase 1 report).

The few-shot exemplars below are hand-written constants illustrating the
feature->label rule. They are not drawn from any generated split.
"""

from __future__ import annotations

import numpy as np
import torch

from .generator import ACT, ALERT, FEATURE_NAMES, IDLE, LABEL_NAMES
from .metrics import summarize

_WORD_TO_LABEL = {name: i for i, name in enumerate(LABEL_NAMES)}

# Column order used in rendered tick lines (subset of FEATURE_NAMES).
_RENDER_COLS = ("bg", "chan_a", "chan_b", "pulse", "decoy", "sustained_energy")
_RENDER_LABEL = {"bg": "bg", "chan_a": "A", "chan_b": "B", "pulse": "P",
                 "decoy": "D", "sustained_energy": "E"}


def render_tick(tick: int, features_row: np.ndarray) -> str:
    parts = [f"t{tick}"]
    for col in _RENDER_COLS:
        parts.append(f"{_RENDER_LABEL[col]}={features_row[FEATURE_NAMES.index(col)]:.2f}")
    return " ".join(parts)


def _row(bg=0.12, a=0.02, b=0.01, p=0.03, d=0.02, e=0.03):
    row = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    row[FEATURE_NAMES.index("bg")] = bg
    row[FEATURE_NAMES.index("chan_a")] = a
    row[FEATURE_NAMES.index("chan_b")] = b
    row[FEATURE_NAMES.index("pulse")] = p
    row[FEATURE_NAMES.index("decoy")] = d
    row[FEATURE_NAMES.index("sustained_energy")] = e
    return row


def _exemplar(rows: list[np.ndarray], answer: str) -> str:
    lines = [render_tick(t, r) for t, r in enumerate(rows)]
    return "Ticks:\n" + "\n".join(lines) + f"\nAt the final tick answer: {answer}"


FEWSHOT_EXEMPLARS = "\n\n".join([
    # A spike alone -> idle (no following B within the window).
    _exemplar([_row(), _row(a=0.98), _row(), _row()], "idle"),
    # A then B within the window -> act at the B tick (final tick here).
    _exemplar([_row(), _row(a=0.99), _row(), _row(b=1.02)], "act"),
    # Decoy spike alone -> idle.
    _exemplar([_row(d=0.02), _row(), _row(d=0.96), _row()], "idle"),
    # Sustained energy high for 3 ticks -> alert at the third tick.
    _exemplar([_row(e=0.92), _row(e=0.88), _row(e=0.95)], "alert"),
])

INSTRUCTIONS = (
    "You monitor a stream of sensor ticks. Each tick has channels "
    "bg (background), A, B, P (periodic pulse), D (decoy), E (sustained energy). "
    "Rules: answer act only at a tick where B is high (near 1.0) AND A was high "
    "within the previous 12 ticks; answer alert only when E has been high "
    "(near 0.9) for 3 ticks in a row including the final tick; otherwise answer idle. "
    "Pulses on P and spikes on D alone are idle. Answer with exactly one word: idle, act, or alert."
)


def build_poll_prompt(window_features: np.ndarray, start_tick: int) -> str:
    lines = [render_tick(start_tick + i, row)
             for i, row in enumerate(window_features)]
    return (
        f"{INSTRUCTIONS}\n\nExamples:\n{FEWSHOT_EXEMPLARS}\n\n"
        "Now classify this stream. Ticks:\n"
        + "\n".join(lines)
        + "\nAt the final tick answer:"
    )


def parse_answer(text: str) -> int:
    lowered = text.lower()
    best_label, best_pos = IDLE, None
    for word, label in _WORD_TO_LABEL.items():
        pos = lowered.find(word)
        if pos != -1 and (best_pos is None or pos < best_pos):
            best_label, best_pos = label, pos
    return best_label


@torch.no_grad()
def polling_predict(model, tokenizer, features: np.ndarray,
                    poll_interval: int = 10, device: str = "cuda",
                    max_new_tokens: int = 4) -> tuple[np.ndarray, dict]:
    """Run the polling baseline over one episode.

    Returns (predictions (T,), stats) where predictions are IDLE except at
    poll ticks. Stats count prompt/generated tokens and generation calls.
    """
    total = features.shape[0]
    preds = np.full(total, IDLE, dtype=np.int64)
    stats = {"polls": 0, "prompt_tokens": 0, "generated_tokens": 0,
             "unparsed": 0}
    pad_id = tokenizer.eos_token_id
    for poll_end in range(poll_interval, total + 1, poll_interval):
        start = poll_end - poll_interval
        prompt = build_poll_prompt(features[start:poll_end], start)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        stats["prompt_tokens"] += int(inputs["input_ids"].shape[1])
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        stats["generated_tokens"] += int(new_tokens.shape[0])
        stats["polls"] += 1
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if not any(word in text.lower() for word in _WORD_TO_LABEL):
            stats["unparsed"] += 1
        preds[poll_end - 1] = parse_answer(text)
    return preds, stats


def evaluate_polling(model, tokenizer, episodes, device: str = "cuda",
                     poll_interval: int = 10, max_new_tokens: int = 4) -> dict:
    import time

    y_true, y_pred = [], []
    agg = {"polls": 0, "prompt_tokens": 0, "generated_tokens": 0, "unparsed": 0}
    started = time.perf_counter()
    if device == "cuda":
        torch.cuda.synchronize()
    for ep in episodes:
        pred, stats = polling_predict(model, tokenizer, ep.features,
                                      poll_interval=poll_interval, device=device,
                                      max_new_tokens=max_new_tokens)
        y_true.append(ep.labels)
        y_pred.append(pred)
        for key in agg:
            agg[key] += stats[key]
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    result = summarize(y_true, y_pred)
    result["compute"] = {
        **agg,
        "episodes": len(episodes),
        "ticks": int(sum(ep.ticks for ep in episodes)),
        "elapsed_s": float(elapsed),
        "generation_calls_per_s": float(agg["polls"] / elapsed) if elapsed else 0.0,
        "prompt_tokens_per_s": float(agg["prompt_tokens"] / elapsed) if elapsed else 0.0,
        "total_tokens_per_s": float(
            (agg["prompt_tokens"] + agg["generated_tokens"]) / elapsed) if elapsed else 0.0,
        "poll_interval_ticks": int(poll_interval),
        "max_new_tokens": int(max_new_tokens),
        "note": "predictions emitted only at poll ticks; other ticks scored as idle",
    }
    return result
