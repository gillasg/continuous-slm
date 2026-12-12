#!/usr/bin/env python3
"""Build reports/metrics-phase5-demo.json from the demo run + QA results."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from continuous_slm.demo.timeline import ReplayRuntime  # noqa: E402


def main() -> int:
    rt = ReplayRuntime(ROOT / "reports/replay-phase4-openended.json",
                       ROOT / "reports/metrics-phase4-openended.json")
    qa = json.loads((ROOT / "reports/phase5-demo-qa/qa-results.json").read_text())
    p4 = json.loads((ROOT / "reports/metrics-phase4-openended.json").read_text())
    probes = p4["brain_monitor_probes"]["test"]

    rows = []
    for c in rt.catalog():
        m = rt.build(c["id"])["meta"]
        rows.append({
            "id": c["id"], "category": c["category"], "subtype": c["subtype"],
            "seed": c["seed"], "ticks": m["ticks"],
            "event_start_tick": (m["mid_event"] or {}).get("start"),
            "event_end_tick": (m["mid_event"] or {}).get("end"),
            "probe_cross_tick": m["probe_cross_tick"],
            "probe_cross_recorded": m["probe_cross_recorded"],
            "first_post_event_emission_tick": m["first_post_event_emission_tick"],
            "probe_lead_ticks": m["probe_lead_ticks"],
            "pivot_latency_from_event_end_ticks": m["pivot_latency_from_event_end_ticks"],
            "pass": m["pass"],
        })

    out = {
        "phase": "5",
        "part": "A - live interactive full-duplex browser demo",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": {
            "provider": "Linux VPS (the control host kept separate; no GPU used)",
            "cpu_count": 6, "ram_gb": 11,
            "note": "server, WebSocket plumbing, UI and QA all built and run on CPU",
        },
        "deliverables": {
            "page": "src/continuous_slm/demo/static/index.html (one file, no CDN, no build step)",
            "server": "src/continuous_slm/demo/server.py (FastAPI + uvicorn WebSocket)",
            "runtimes": {
                "replay": "src/continuous_slm/demo/timeline.py (torch-free recorded Phase-4 stream)",
                "live": "src/continuous_slm/demo/live.py (real model; needs a checkpoint)",
            },
            "service": "scripts/continuous-slm-demo.service + scripts/install-demo-service.sh",
            "qa": "scripts/qa_demo_playwright.py",
            "tests": "tests/test_demo_timeline.py",
        },
        "service": {
            "unit": "continuous-slm-demo.service",
            "scope": "systemd --user (linger enabled)",
            "bind": "0.0.0.0:8770",
            "url_tailscale": "http://127.0.0.1:8770/",
            "url_local": "http://127.0.0.1:8770/",
            "state": "active (running), enabled",
            "health": {"ok": True, "mode": "replay", "episodes": len(rt.catalog())},
        },
        "provenance": {
            "emitted_tokens": "recorded Phase-4 output (reports/replay-phase4-openended.json, 26 episodes)",
            "tick_numbers_and_event_spans": "recorded",
            "probe_crossing_ticks": "recorded per-episode probe crossings (metrics-phase4-openended.json)",
            "probe_score_curve": "interpolated between ticks; Phase-4 probe weights were not persisted",
            "probe_source_tag": rt.probe_source,
            "live_mode": "runs the real model when a checkpoint exists; benchmark4 --save-dir now persists one",
        },
        "catalog": {"episodes": len(rt.catalog()),
                    "by_category": dict(Counter(c["category"] for c in rt.catalog()))},
        "phase4_probe_reference": {
            "test_accuracy": probes["interruption_detected"]["accuracy"],
            "recorded_lead_ticks": probes["interruption_lead_time"]["lead_before_emitted_pivot_ticks"],
            "recorded_crossing_latency_ticks": probes["interruption_lead_time"]["latency_from_mid_event_start_ticks"],
        },
        "lead_audit": rt.lead_audit(),
        "episodes": rows,
        "qa": {
            "script": "scripts/qa_demo_playwright.py",
            "results": "reports/phase5-demo-qa/qa-results.json",
            "ok": qa["ok"],
            "checks_total": len(qa["checks"]),
            "checks_passed": sum(1 for v in qa["checks"].values() if v["ok"]),
            "checks": qa["checks"],
            "replay_markers": qa["replay_run"]["markers"],
            "live_markers": qa["live_run"]["markers"],
            "screenshots": qa["screenshots"],
        },
        "limitations": [
            "The trained Phase-4 weights (LoRA adapter, channel vectors, probes) were never persisted - the Colab VM was ephemeral. The shipped demo therefore plays the recorded stream; live inference is implemented and unit-tested on a random-weight CPU trunk but cannot show real English until a checkpoint exists.",
            "In replay mode the probe crossing tick is the recorded one; only the score curve between ticks is interpolated, because per-tick probe logits were not exported.",
            "Replay mode is a recording: 'deliver interruption' seeks the playhead to the recorded interruption tick; it does not change what the model receives.",
            "Cat-5 (long horizon) was excluded from the Phase-4 probe bundles, so its crossing tick is rule-derived (interruption start) and flagged probe_cross_recorded=false.",
            "Only held-out Phase-4 test episodes are shown; arbitrary typed facts are a live-mode feature.",
        ],
    }
    path = ROOT / "reports/metrics-phase5-demo.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    print(json.dumps(out["lead_audit"]["comparison"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
