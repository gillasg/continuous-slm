"""Training loop for the streaming arm (projector + head [+ optional LoRA]).

The backbone is frozen in the head-only arm; gradients still flow through
it to the projector because the trainable quantities are the input
embeddings. Batches are padded episodes with a tick attention mask; the
loss is per-tick cross-entropy with balanced class weights and masking
over padding. The best checkpoint (by validation macro-F1) over the
trainable parameters is retained and restored at the end of training.
"""

from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn

from .generator import Episode
from .metrics import tick_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collate(episodes: list[Episode], device: str):
    max_t = max(ep.ticks for ep in episodes)
    batch_x = torch.zeros(len(episodes), max_t, episodes[0].features.shape[1])
    batch_y = torch.full((len(episodes), max_t), -100, dtype=torch.long)
    mask = torch.zeros(len(episodes), max_t, dtype=torch.long)
    for i, ep in enumerate(episodes):
        batch_x[i, :ep.ticks] = torch.from_numpy(ep.features)
        batch_y[i, :ep.ticks] = torch.from_numpy(ep.labels)
        mask[i, :ep.ticks] = 1
    return (batch_x.to(device), batch_y.to(device), mask.to(device))


def _trainable_state(model: nn.Module) -> dict:
    keep = {}
    wanted = set()
    for group in (getattr(model, "projector", None), getattr(model, "head", None)):
        if group is not None:
            wanted.update(id(p) for p in group.parameters())
    wanted.add(id(model.tick_embedding))
    for name, p in model.backbone_outer.named_parameters():
        if p.requires_grad:
            wanted.add(id(p))
    for name, p in model.named_parameters():
        if id(p) in wanted:
            keep[name] = p.detach().cpu().clone()
    return keep


def _restore_state(model: nn.Module, state: dict) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if name in params:
                params[name].copy_(value.to(params[name].device))


@torch.no_grad()
def evaluate_full_forward(model: nn.Module, episodes: list[Episode],
                          device: str, batch_size: int = 16) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for i in range(0, len(episodes), batch_size):
        chunk = episodes[i:i + batch_size]
        x, y, mask = collate(chunk, device)
        logits = model(x, attention_mask=mask)
        pred = logits.argmax(dim=-1).cpu().numpy()
        for j, ep in enumerate(chunk):
            y_true.append(ep.labels)
            y_pred.append(pred[j, :ep.ticks])
    return tick_metrics(y_true, y_pred)


def train_stream_model(model: nn.Module, train_episodes: list[Episode],
                       val_episodes: list[Episode], device: str,
                       epochs: int = 15, lr: float = 1e-3, batch_size: int = 16,
                       seed: int = 0, weight_decay: float = 0.01) -> dict:
    """Train projector+head (+tick embedding, +LoRA if attached)."""
    set_seed(seed)
    model.to(device)
    params = [p for p in model.trainable_parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters")
    counts = np.bincount(np.concatenate([ep.labels for ep in train_episodes]),
                         minlength=3).astype(np.float64)
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_episodes) / batch_size)
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup = max(int(0.05 * total_steps), 1)

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    rng = random.Random(seed)
    order = list(range(len(train_episodes)))
    history = []
    best_f1, best_state, best_epoch = -1.0, None, -1
    step = 0
    for epoch in range(epochs):
        model.train()
        # Backbone dropout does not exist in Qwen3; eval()-only submodules
        # (none) are unaffected. Projector/head dropout stays active.
        rng.shuffle(order)
        epoch_loss, seen = 0.0, 0
        for i in range(0, len(order), batch_size):
            chunk = [train_episodes[j] for j in order[i:i + batch_size]]
            x, y, mask = collate(chunk, device)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, attention_mask=mask)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(chunk)
            seen += len(chunk)
            step += 1
        val = evaluate_full_forward(model, val_episodes, device)
        history.append({"epoch": epoch, "train_loss": epoch_loss / max(seen, 1),
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch}: loss={history[-1]['train_loss']:.4f} "
              f"val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f} "
              f"val_f1={ {k: round(v, 3) for k, v in val['per_class_f1'].items()} }",
              flush=True)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            best_state = _trainable_state(model)
    if best_state is not None:
        _restore_state(model, best_state)
    final_val = evaluate_full_forward(model, val_episodes, device)
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_f1),
        "final_val_accuracy": final_val["accuracy"],
        "final_val_macro_f1": final_val["macro_f1"],
        "final_val_per_class_f1": final_val["per_class_f1"],
        "class_weights": [float(w) for w in weights],
        "label_counts_train": [int(c) for c in counts],
        "trainable_param_count": int(sum(p.numel() for p in params)),
        "optimizer_steps": int(step),
    }
