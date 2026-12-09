"""Evaluation metrics for the continuous-stream benchmark (numpy only).

Definitions (fixed for Phase 1, do not silently change between arms):

- Per-tick: accuracy, macro-F1 and per-class F1 over all ticks.
- False-alarm rate: fraction of truly-idle ticks predicted non-idle
  (``act`` or ``alert``).
- Per-event: an ``act`` event is a single true ``act`` tick, detected iff
  the prediction at that tick is ``act``. An ``alert`` event is a maximal
  contiguous run of true ``alert`` ticks, detected iff any tick in the run
  is predicted ``alert``. Event precision for ``act`` uses predicted
  ``act`` ticks as denominators; for ``alert`` uses predicted alert runs.
- Reaction latency (ticks): for each true ``act`` tick ``t``, the first
  predicted ``act`` tick in ``[t, t + max_wait]`` minus ``t``; ``None``
  (miss) if there is none. Mean/median over detected events only, plus
  the within-window detection rate. The polling baseline emits decisions
  only at poll boundaries, so its latency is quantized by construction.
"""

from __future__ import annotations

import numpy as np

from .generator import ACT, ALERT, IDLE, LABEL_NAMES

NUM_CLASSES = 3


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_true.ravel(), y_pred.ravel()):
        cm[int(t), int(p)] += 1
    return cm


def per_class_f1(cm: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for c, name in enumerate(LABEL_NAMES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        out[name] = float(f1)
    return out


def tick_metrics(y_true_list: list[np.ndarray], y_pred_list: list[np.ndarray]) -> dict:
    y_true = np.concatenate(y_true_list) if y_true_list else np.array([], dtype=int)
    y_pred = np.concatenate(y_pred_list) if y_pred_list else np.array([], dtype=int)
    cm = confusion_matrix(y_true, y_pred)
    f1s = per_class_f1(cm)
    n = int(y_true.size)
    idle_total = int((y_true == IDLE).sum())
    false_alarms = int(((y_true == IDLE) & (y_pred != IDLE)).sum())
    return {
        "ticks": n,
        "accuracy": float((y_true == y_pred).mean()) if n else 0.0,
        "macro_f1": float(np.mean(list(f1s.values()))) if f1s else 0.0,
        "per_class_f1": f1s,
        "false_alarm_rate": float(false_alarms / idle_total) if idle_total else 0.0,
        "false_alarm_ticks": false_alarms,
        "idle_ticks": idle_total,
        "confusion_matrix": cm.tolist(),
    }


def alert_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """Maximal contiguous [start, end) runs of ALERT."""
    runs: list[tuple[int, int]] = []
    t = 0
    while t < len(labels):
        if labels[t] == ALERT:
            start = t
            while t < len(labels) and labels[t] == ALERT:
                t += 1
            runs.append((start, t))
        else:
            t += 1
    return runs


def event_metrics(y_true_list: list[np.ndarray], y_pred_list: list[np.ndarray],
                  max_wait: int = 10) -> dict:
    act_total = act_detected = 0
    pred_act_total = pred_act_tp = 0
    alert_total = alert_detected = 0
    pred_alert_runs_total = pred_alert_runs_tp = 0
    latencies: list[int] = []
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        true_act = np.flatnonzero(y_true == ACT)
        pred_act = np.flatnonzero(y_pred == ACT)
        act_total += len(true_act)
        pred_act_total += len(pred_act)
        pred_act_set = set(int(x) for x in pred_act)
        pred_act_tp += sum(1 for t in true_act if int(t) in pred_act_set)
        for t in true_act:
            t = int(t)
            act_detected += int(y_pred[t] == ACT)
            hits = [int(p) for p in pred_act if t <= p <= t + max_wait]
            if hits:
                latencies.append(min(hits) - t)
        for start, end in alert_runs(y_true):
            alert_total += 1
            alert_detected += int(bool((y_pred[start:end] == ALERT).any()))
        for start, end in alert_runs(y_pred):
            pred_alert_runs_total += 1
            pred_alert_runs_tp += int(bool((y_true[start:end] == ALERT).any()))
    return {
        "act_event_recall": float(act_detected / act_total) if act_total else 0.0,
        "act_events": int(act_total),
        "act_event_precision": float(pred_act_tp / pred_act_total) if pred_act_total else 0.0,
        "act_predicted_ticks": int(pred_act_total),
        "alert_event_recall": float(alert_detected / alert_total) if alert_total else 0.0,
        "alert_events": int(alert_total),
        "alert_event_precision": float(
            pred_alert_runs_tp / pred_alert_runs_total) if pred_alert_runs_total else 0.0,
        "alert_predicted_runs": int(pred_alert_runs_total),
        "act_latency_mean_ticks": float(np.mean(latencies)) if latencies else None,
        "act_latency_median_ticks": float(np.median(latencies)) if latencies else None,
        "act_latency_detected_within_window": int(len(latencies)),
        "act_latency_detection_rate": float(len(latencies) / act_total) if act_total else 0.0,
        "latency_max_wait_ticks": int(max_wait),
    }


def summarize(y_true_list, y_pred_list, max_wait: int = 10) -> dict:
    return {
        "per_tick": tick_metrics(y_true_list, y_pred_list),
        "per_event": event_metrics(y_true_list, y_pred_list, max_wait=max_wait),
    }
