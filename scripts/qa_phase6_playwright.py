#!/usr/bin/env python3
"""Headless QA for the Phase 6 live demo (tick ordering, not pixels).

Runs against the already-running demo service (default the systemd
instance on port 8770) so no second model copy is started:

    python scripts/qa_phase6_playwright.py [--base-url http://127.0.0.1:8770]

Scenarios
  1. barge-in: play the Python barge-in scenario, fire the scripted
     mid-sentence barge-in, assert probe crossing < first post-event
     emission == event end tick, and Python code in the post-barge text.
  2. log monitor: arms the INFO -> ERROR log script; assert silent idle
     ticks come first, then the probe crosses during/after the ERROR
     line start and before the alert emission, which lands on the
     ERROR line's last tick.
  3. typed fact injection still pivots on the event's last tick.

Screenshots: reports/phase6-demo-qa/
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase6-demo-qa"
WAIT_MS = 600_000  # CPU ticks are slow; generous ceiling per wait


def log(msg: str) -> None:
    print(f"[qa6] {msg}", flush=True)


def health(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/health", timeout=15) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8770")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    results: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "checks": {}, "screenshots": [], "base_url": base}
    ok = True

    def check(name, cond, detail=None):
        nonlocal ok
        results["checks"][name] = {"ok": bool(cond), "detail": detail}
        log(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
        ok = ok and bool(cond)
        return bool(cond)

    def shot(page, name):
        path = OUT / name
        page.screenshot(path=str(path), full_page=False)
        results["screenshots"].append(str(path.relative_to(ROOT)))
        log(f"shot {name}")

    h = health(base)
    results["health"] = h
    log(f"health: {h}")
    check("service is live mode", h.get("mode") == "live", h.get("mode"))
    check("probe comes from checkpoint",
          "checkpoint" in str(h.get("probe_source", "")), h.get("probe_source"))

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1560, "height": 1000},
                                device_scale_factor=1)
        page.goto(base + "/", wait_until="load")
        page.wait_for_function(
            "window.__demo && window.__demo.mode === 'live'", timeout=60000)
        check("page reports live mode", True, page.inner_text("#modeBadge"))
        catalog = page.evaluate("window.__demo.catalog")
        results["catalog"] = catalog
        by_slug = {c.get("scenario"): c["id"] for c in catalog}
        check("log monitor scenario in catalogue", "log_monitor" in by_slug,
              str(by_slug))
        check("barge-in scenario in catalogue", "barge_in_python" in by_slug,
              str(by_slug))
        shot(page, "01-live-loaded.png")

        # ---- 1. barge-in mid-sentence --------------------------------------
        page.select_option("#episode", str(by_slug["barge_in_python"]))
        page.click("#loadBtn")
        page.wait_for_function("window.__demo.meta && window.__demo.meta.id !== null",
                               timeout=60000)
        page.click("#playBtn")
        page.wait_for_function(
            "window.__demo.frames.filter(f => f.channel === 'gen' && f.role === 'gen_a').length >= 10",
            timeout=WAIT_MS)
        shot(page, "02-barge-mid-generation.png")
        page.click("#bargeScriptBtn")
        page.wait_for_function(
            "window.__demo.markers.firstPost !== null", timeout=WAIT_MS)
        # CPU ticks are slow: give generation a few ticks to reach the fence.
        try:
            page.wait_for_function(
                "window.__demo.frames.filter(f => f.role === 'gen_b' && f.out)"
                ".map(f => f.out).join('').includes('```')",
                timeout=WAIT_MS)
        except Exception:
            pass
        shot(page, "03-barge-pivot.png")
        barge = page.evaluate("""() => {
          const s = window.__demo, f = s.frames;
          const ev = f.filter(x => x.channel === 'event' && x.in_role === 'barge_in');
          const post = f.filter(x => x.out && x.role === 'gen_b');
          return {
            markers: s.markers,
            eventStart: ev.length ? ev[0].tick : null,
            eventEnd: ev.length ? ev[ev.length - 1].tick : null,
            firstCross: (f.find(x => x.probe != null && x.probe >= 0.5) || {}).tick ?? null,
            postText: post.map(x => x.out).join(''),
            nPost: post.length,
          };
        }""")
        results["barge_run"] = barge
        check("barge event streamed into the cache", barge["eventEnd"] is not None,
              f"event {barge['eventStart']}..{barge['eventEnd']}")
        check("barge pivot lands on the event's last tick",
              barge["markers"]["firstPost"] == barge["eventEnd"],
              f"{barge['markers']['firstPost']} == {barge['eventEnd']}")
        check("probe crossed before the barge pivot",
              barge["firstCross"] is not None
              and barge["firstCross"] < barge["markers"]["firstPost"],
              f"cross {barge['firstCross']} < pivot {barge['markers']['firstPost']}")
        check("post-barge text is Python code",
              "```" in barge["postText"] or "print(" in barge["postText"],
              barge["postText"][:120])

        # ---- 2. log / bug-alert monitor ------------------------------------
        page.select_option("#episode", str(by_slug["log_monitor"]))
        page.click("#loadBtn")
        page.wait_for_timeout(500)
        page.click("#logScriptBtn")
        page.wait_for_function(
            "window.__demo.frames.some(f => f.role === 'alert' && f.out)",
            timeout=WAIT_MS)
        # Wait for the alert text itself (not idle tokens) to arrive.
        try:
            page.wait_for_function(
                "window.__demo.frames.filter(f => f.role === 'alert' && f.out)"
                ".map(f => f.out).join('').includes('503')",
                timeout=WAIT_MS)
        except Exception:
            pass
        page.wait_for_timeout(500)
        shot(page, "04-log-monitor-alert.png")
        logrun = page.evaluate("""() => {
          const s = window.__demo, f = s.frames;
          const err = f.filter(x => x.channel === 'event' && x.in_role === 'log_error');
          const info = f.filter(x => x.channel === 'event' && x.in_role === 'log_normal');
          const alert = f.filter(x => x.role === 'alert' && x.out);
          const errStart = err.length ? err[0].tick : null;
          const crossAfterErr = errStart == null ? null :
            (f.find(x => x.tick >= errStart && x.probe != null && x.probe >= 0.5) || {}).tick ?? null;
          return {
            markers: s.markers,
            infoSpan: info.length ? [info[0].tick, info[info.length-1].tick] : null,
            errSpan: err.length ? [errStart, err[err.length-1].tick] : null,
            alertTick: alert.length ? alert[0].tick : null,
            alertText: alert.map(x => x.out).join(''),
            crossAfterErr: crossAfterErr,
            idleBeforeErr: f.filter(x => x.role === 'idle' && errStart != null && x.tick < errStart).length,
            probeSrc: s.probeSource,
          };
        }""")
        results["log_run"] = logrun
        check("INFO log line streamed first", logrun["infoSpan"] is not None,
              str(logrun["infoSpan"]))
        check("silent idle ticks before the ERROR line",
              logrun["idleBeforeErr"] >= 10, f"{logrun['idleBeforeErr']} idle ticks")
        check("ERROR line streamed into the cache", logrun["errSpan"] is not None,
              str(logrun["errSpan"]))
        check("alert lands on the ERROR line's last tick",
              logrun["alertTick"] is not None and logrun["errSpan"] is not None
              and logrun["alertTick"] == logrun["errSpan"][1],
              f"alert {logrun['alertTick']} vs err end {logrun['errSpan']}")
        check("probe crosses during/after ERROR start, before alert",
              logrun["crossAfterErr"] is not None
              and logrun["alertTick"] is not None
              and logrun["crossAfterErr"] < logrun["alertTick"],
              f"cross {logrun['crossAfterErr']} < alert {logrun['alertTick']}")
        check("alert text emitted by the live model (not idle tokens)",
              len(logrun["alertText"].replace(" idle", "").strip()) > 0
              and "503" in logrun["alertText"],
              logrun["alertText"][:160])

        # ---- 3. typed fact injection ---------------------------------------
        page.select_option("#episode", str(by_slug["fact_update"]))
        page.click("#loadBtn")
        page.wait_for_timeout(500)
        page.click("#playBtn")
        page.wait_for_function(
            "window.__demo.frames.some(f => f.channel === 'gen')", timeout=WAIT_MS)
        page.fill("#factinput", "Boarding update: proceed to gate J23 now.")
        page.click("#injectBtn")
        page.wait_for_function(
            "window.__demo.markers.firstPost !== null", timeout=WAIT_MS)
        time.sleep(0.5)
        shot(page, "05-typed-fact-pivot.png")
        typed = page.evaluate("""() => {
          const s = window.__demo, f = s.frames;
          const ev = f.filter(x => x.channel === 'event' && x.in_role !== 'initial_request');
          return {
            markers: s.markers,
            eventEnd: ev.length ? ev[ev.length-1].tick : null,
            firstCross: (f.find(x => x.probe != null && x.probe >= 0.5) || {}).tick ?? null,
          };
        }""")
        results["typed_run"] = typed
        check("typed fact pivot on the event's last tick",
              typed["markers"]["firstPost"] is not None
              and typed["markers"]["firstPost"] == typed["eventEnd"],
              f"{typed['markers']['firstPost']} == {typed['eventEnd']}")
        check("typed fact probe crossed first",
              typed["firstCross"] is not None
              and typed["markers"]["firstPost"] is not None
              and typed["firstCross"] < typed["markers"]["firstPost"],
              f"{typed['firstCross']} < {typed['markers']['firstPost']}")

        browser.close()

    results["ok"] = ok
    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (OUT / "qa-results.json").write_text(json.dumps(results, indent=1))
    log(f"overall: {'PASS' if ok else 'FAIL'}")
    log(f"results -> {OUT / 'qa-results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
