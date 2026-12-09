import numpy as np

from continuous_slm.generator import ACT, ALERT, IDLE
from continuous_slm.metrics import alert_runs, summarize, tick_metrics


def test_perfect_predictions():
    y_true = [np.array([IDLE, ACT, ALERT, ALERT, IDLE])]
    res = summarize(y_true, [y_true[0].copy()])
    assert res["per_tick"]["accuracy"] == 1.0
    assert res["per_tick"]["macro_f1"] == 1.0
    assert res["per_event"]["act_event_recall"] == 1.0
    assert res["per_event"]["alert_event_recall"] == 1.0
    assert res["per_event"]["act_latency_mean_ticks"] == 0.0
    assert res["per_tick"]["false_alarm_rate"] == 0.0


def test_known_confusion_and_false_alarm():
    # 4 idle ticks, 1 predicted act on an idle tick -> FAR 1/4;
    # the true act tick is missed (predicted idle).
    y_true = [np.array([IDLE, IDLE, IDLE, IDLE, ACT])]
    y_pred = [np.array([IDLE, ACT, IDLE, IDLE, IDLE])]
    res = summarize(y_true, y_pred)
    assert res["per_tick"]["false_alarm_rate"] == 0.25
    assert res["per_event"]["act_event_recall"] == 0.0
    assert res["per_event"]["act_latency_mean_ticks"] is None
    assert res["per_tick"]["per_class_f1"]["act"] == 0.0


def test_latency_within_window():
    y_true = [np.array([IDLE, ACT, IDLE, IDLE, IDLE, IDLE])]
    y_pred = [np.array([IDLE, IDLE, IDLE, ACT, IDLE, IDLE])]  # 2 ticks late
    res = summarize(y_true, y_pred, max_wait=10)
    assert res["per_event"]["act_latency_mean_ticks"] == 2.0
    assert res["per_event"]["act_latency_detection_rate"] == 1.0
    # Outside the wait window counts as a miss for latency.
    res2 = summarize(y_true, [np.array([IDLE, IDLE, IDLE, IDLE, IDLE, ACT])],
                     max_wait=3)
    assert res2["per_event"]["act_latency_mean_ticks"] is None


def test_alert_runs_and_event_recall():
    labels = np.array([IDLE, ALERT, ALERT, IDLE, ALERT, ALERT, ALERT])
    assert alert_runs(labels) == [(1, 3), (4, 7)]
    y_pred = [np.array([IDLE, IDLE, ALERT, IDLE, IDLE, IDLE, IDLE])]
    res = summarize([labels], y_pred)
    # First run detected (one alert inside), second run missed.
    assert res["per_event"]["alert_event_recall"] == 0.5
    assert res["per_event"]["alert_events"] == 2


def test_tick_metrics_empty_safe():
    res = tick_metrics([], [])
    assert res["ticks"] == 0 and res["accuracy"] == 0.0
