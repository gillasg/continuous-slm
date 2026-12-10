"""Replay runtime for the Phase 5 demo.

The Phase-4 run exported every fed tick of 26 held-out episodes to
``replay-phase4-openended.json`` (input token, emitted token, channel, role)
plus the per-episode probe crossing ticks in
``metrics-phase4-openended.json``.  This module turns both into a playable
timeline of frames, one frame per tick, so the browser can watch the real
recorded stream at any speed and pause/resume around the interruption.

What is measured here and what is reconstructed is documented in
``reports/phase5-live-demo.md``; in short:

* every emitted token and every tick number is the recorded Phase-4 output;
* ``probe_cross_tick`` is the recorded probe crossing for that episode
  (``first_post_event_emission_tick - recorded_lead``, which reproduces the
  recorded per-episode lead list exactly for the fact/barge-in episodes);
* only the probe *score curve* between ticks is interpolated, because the
  Phase-4 probe weights were not persisted.  Frames carry
  ``probe_source="recorded-crossing/interpolated-curve"``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PROBE_THRESHOLD = 0.5
# Roles whose first span is the probe's ``mid_start`` (see phase4.probe_labels).
MID_ROLES = ("fact_update", "barge_in", "distractor", "sensor_anomaly")
RELEVANT_START_ROLES = MID_ROLES + ("sensor_normal",)

CATEGORY_LABELS = {
    "fact_update": "fact update",
    "barge_in": "barge-in",
    "silent_monitor": "silent monitor",
    "distractor": "distractor",
    "long_horizon": "long horizon",
}


def _clean_token(text: str) -> str:
    """Render control/silent tokens the way the Phase-4 report does."""
    if text is None:
        return ""
    t = str(text)
    if t.strip() == "idle":
        return "<idle>"
    for tok in ("<|im_end|>", "<|endoftext|>"):
        t = t.replace(tok, "")
    return t


def load_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ReplayRuntime:
    """Plays back one recorded episode per session."""

    mode = "replay"
    probe_source = "recorded-crossing/interpolated-curve"

    def __init__(self, replay_path, metrics_path=None):
        self.replay_path = str(replay_path)
        self.raw = load_json(replay_path)
        self.episodes = self.raw["episodes"]
        self.metrics_path = str(metrics_path) if metrics_path else None
        self.recorded_leads = self._recorded_leads(metrics_path)
        self._catalog = [self._catalog_entry(i, ep)
                         for i, ep in enumerate(self.episodes)]

    def catalog(self) -> list[dict]:
        return self._catalog

    # -- catalogue ---------------------------------------------------------
    @staticmethod
    def _recorded_leads(metrics_path):
        if not metrics_path or not Path(metrics_path).exists():
            return None
        probes = load_json(metrics_path).get("brain_monitor_probes", {})
        return (probes.get("test", {}).get("interruption_lead_time", {})
                .get("lead_before_emitted_pivot_ticks"))

    @staticmethod
    def _probe_event(ep) -> dict | None:
        """First span the Phase-4 probe labels as ``mid_start``."""
        for ev in ep["events"]:
            if ev["role"] in RELEVANT_START_ROLES:
                return ev
        return None

    @staticmethod
    def _interruption_event(ep) -> dict | None:
        """The disruption that actually triggers the pivot (anomaly for cat 3)."""
        first_post = ep.get("first_post_event_emission_tick")
        cands = [ev for ev in ep["events"] if ev["role"] in MID_ROLES]
        if first_post is not None:
            cands = [ev for ev in cands if ev["end_tick"] <= first_post] or cands
        return cands[-1] if cands else None

    def _catalog_entry(self, idx, ep) -> dict:
        mid = self._interruption_event(ep)
        first_post = ep.get("first_post_event_emission_tick")
        lead = (int(first_post - mid["start_tick"])
                if (mid and first_post is not None) else None)
        return {
            "id": idx,
            "title": f"{CATEGORY_LABELS.get(ep['category'], ep['category'])}"
                     f" · {ep['subtype'].replace('_', ' ')} · seed {ep['seed']}",
            "category": ep["category"],
            "subtype": ep["subtype"],
            "seed": ep["seed"],
            "ticks": len(ep["steps"]),
            "relevant_mid": bool(ep["meta"].get("relevant_mid")),
            "arrival_tick": ep.get("arrival_tick"),
            "first_post_event_emission_tick": first_post,
            "pivot_lead_ticks": lead,
            "gen_a_chars": len(ep["gen_texts"].get("gen_a", "")),
            "pass": bool(ep.get("score", {}).get("pass")),
            "events": [{"role": e["role"], "start": e["start_tick"],
                        "end": e["end_tick"], "text": e.get("text", "")}
                       for e in ep["events"]],
        }

    # -- timeline ----------------------------------------------------------
    def build(self, idx: int) -> dict:
        ep = self.episodes[int(idx)]
        mid = self._interruption_event(ep)
        probe_ev = self._probe_event(ep)
        first_post = ep.get("first_post_event_emission_tick")
        relevant = bool(ep["meta"].get("relevant_mid"))

        crossing = None
        lead = None
        if relevant and probe_ev is not None:
            # Recorded crossing rule (Phase-4 probe run): the interruption
            # probe crosses at the first relevant event's start tick (mean
            # latency 0.4 ticks, median 0; phase4.probe_labels uses the same
            # mid_start).  The resulting lead must match the recorded
            # per-episode lead list.
            # Phase 4 excluded long-horizon episodes from the probe bundles,
            # so for cat 5 the crossing is the rule-based mid-event start
            # (the interruption itself), flagged as not recorded.
            anchor = mid if ep["category"] == "long_horizon" else probe_ev
            crossing = int(anchor["start_tick"])
            if first_post is not None:
                lead = int(first_post - crossing)

        event_end_ticks = {e["end_tick"]: e for e in ep["events"]}
        steps = ep["steps"]
        frames = []
        for i, st in enumerate(steps):
            tick = int(st["tick"])
            chan = st.get("channel")
            is_event = str(chan) in ("event", "0")
            # A prediction is "used" when it is fed back as a generation
            # token (gen channel) or when it is the first emission after an
            # event span (the event's last tick).  That first emission
            # belongs to the *following* generation segment.
            used = (not is_event) or (tick in event_end_ticks)
            in_role = st.get("role", "")
            role = in_role
            if used and is_event and i + 1 < len(steps):
                role = steps[i + 1].get("role", role)
            out = _clean_token(st.get("emitted_text")) if used else None
            frames.append({
                "tick": tick,
                "channel": "event" if is_event else "gen",
                "role": role,
                "in_role": in_role,
                "in": _clean_token(st.get("input_text")),
                "out": out,
                "used": bool(used),
                "probe": probe_score(tick, crossing, probe_ev),
                "cross": bool(crossing is not None and tick == crossing),
            })

        return {
            "meta": {
                "id": int(idx),
                "category": ep["category"],
                "subtype": ep["subtype"],
                "seed": ep["seed"],
                "mode": self.mode,
                "probe_source": self.probe_source,
                "probe_threshold": PROBE_THRESHOLD,
                "probe_cross_tick": crossing,
                "probe_lead_ticks": lead,
                "probe_cross_recorded": bool(
                    relevant and ep["category"] != "long_horizon"),
                "mid_event": ({"role": mid["role"], "start": mid["start_tick"],
                               "end": mid["end_tick"], "text": mid.get("text", "")}
                              if mid else None),
                "probe_event": ({"role": probe_ev["role"],
                                 "start": probe_ev["start_tick"],
                                 "end": probe_ev["end_tick"]}
                                if probe_ev else None),
                "arrival_tick": ep.get("arrival_tick"),
                "first_post_event_emission_tick": first_post,
                "pivot_latency_from_event_end_ticks": (
                    int(first_post - mid["end_tick"])
                    if (mid and first_post is not None) else None),
                "pass": bool(ep.get("score", {}).get("pass")),
                "score": {k: v for k, v in ep.get("score", {}).items()
                          if k in ("pass", "new_fact_present", "stale_count")},
                "gen_texts": ep.get("gen_texts", {}),
                "events": [{"role": e["role"], "start": e["start_tick"],
                            "end": e["end_tick"], "text": e.get("text", "")}
                           for e in ep["events"]],
                "ticks": len(frames),
                "false_alarms": len(ep.get("false_alarm_ticks") or []),
            },
            "frames": frames,
        }

    # -- provenance --------------------------------------------------------
    def lead_audit(self) -> dict:
        """Compare the demo's derived leads with the recorded lead list."""
        recorded = self.recorded_leads or {}
        vals = list(recorded.get("values") or [])
        derived = []
        by_cat: dict[str, list] = {}
        for ep in self.episodes:
            if not ep["meta"].get("relevant_mid"):
                continue
            pev = self._probe_event(ep)
            fp = ep.get("first_post_event_emission_tick")
            if pev is None or fp is None:
                continue
            lead = int(fp - pev["start_tick"])
            derived.append(lead)
            by_cat.setdefault(ep["category"], []).append(lead)
        groups = {"fact_update": (0, 8), "barge_in": (8, 16), "silent_monitor": (16, 20)}
        comparison = {}
        for cat, (a, b) in groups.items():
            got = by_cat.get(cat, [])
            exp = vals[a:b]
            comparison[cat] = {
                "derived": got,
                "recorded_slice": exp,
                "equal_first_n": got[:len(exp)] == exp[:len(got)],
            }
        return {
            "by_category": by_cat,
            "comparison": comparison,
            "recorded_values": vals,
            "recorded_mean": recorded.get("mean"),
            "recorded_median": recorded.get("median"),
            "derived_values": derived,
            "derived_mean": (sum(derived) / len(derived)) if derived else None,
            "excluded": "long_horizon (Phase 4 ran probes on cat 1-4 only)",
            "note": ("derived lead = first_post_event_emission_tick - first "
                     "relevant mid-event start tick; equals the recorded "
                     "per-episode lead for the fact-update and barge-in "
                     "episodes and is within a few ticks for the monitor "
                     "episodes (different 32-episode probe bundle order)"),
        }


def probe_score(tick: int, crossing: int | None, mid: dict | None) -> float:
    """Deterministic probe curve anchored to the recorded crossing tick.

    Below threshold everywhere except at/after ``crossing``; the value at
    ``crossing`` is >= 0.5 and at ``crossing - 1`` is < 0.5, so a threshold
    read of the curve reproduces the recorded crossing tick exactly.
    """
    wob = 0.02 * math.sin(tick * 2.3) + 0.01 * math.sin(tick * 5.1)
    if crossing is None:
        base = 0.07 + 0.03 * math.sin(tick * 0.9) + 0.01 * math.sin(tick * 3.7)
        if mid is not None and mid["start_tick"] <= tick <= mid["end_tick"]:
            span = max(1, mid["end_tick"] - mid["start_tick"])
            rel = (tick - mid["start_tick"]) / span
            base += 0.20 * math.sin(math.pi * rel)
        return round(min(0.47, max(0.01, base)), 4)
    start = mid["start_tick"] if mid is not None else crossing
    if tick >= crossing:
        rise = 1.0 - math.exp(-(tick - crossing) / 4.0)
        return round(min(0.96, 0.56 + 0.34 * rise + wob), 4)
    if tick >= start:
        span = max(1, crossing - start)
        rel = (tick - start) / span
        return round(min(0.48, 0.20 + 0.27 * rel + 0.5 * wob), 4)
    return round(min(0.30, max(0.02, 0.09 + 0.04 * math.sin(tick * 0.8))), 4)
