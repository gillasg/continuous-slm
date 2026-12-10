#!/usr/bin/env python3
"""Headless QA for the continuous-slm Phase 5 demo.

Starts the demo server itself, drives it with Playwright/Chromium and asserts
the *tick ordering* (not pixels):

  1. replay runtime: the interruption probe crosses strictly before the first
     post-event emission, the pivot lands on the interruption's last tick
     (0 extra ticks), and the probe curve is below threshold before the
     crossing tick;
  2. live (tiny CPU trunk) runtime: a typed fact injected mid-generation is
     fed into the same cache stream and the pivot is emitted on the event's
     last tick, again with the probe crossing first.

Screenshots land in reports/phase5-demo-qa/.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase5-demo-qa"
PY = sys.executable


def log(msg: str) -> None:
    print(f"[qa] {msg}", flush=True)


def wait_port(port: int, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.4)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.25)
    raise RuntimeError(f"port {port} never opened")


def start_server(port: int, extra: list[str], tag: str = "server") -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"{tag}-server.log", "w")
    cmd = [PY, "-m", "continuous_slm.demo", "--host", "127.0.0.1",
           "--port", str(port), *extra]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log,
                            stderr=subprocess.STDOUT, text=True)
    wait_port(port)
    return proc


def health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
        return json.loads(r.read().decode())


def main() -> int:
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    results: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "checks": {}, "screenshots": [], "servers": {}}
    ok = True

    def check(name: str, cond: bool, detail=None) -> bool:
        nonlocal ok
        results["checks"][name] = {"ok": bool(cond), "detail": detail}
        log(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
        ok = ok and bool(cond)
        return bool(cond)

    def shot(page, name: str) -> None:
        path = OUT / name
        page.screenshot(path=str(path), full_page=False)
        results["screenshots"].append(str(path.relative_to(ROOT)))
        log(f"shot {name}")

    replay_port, live_port = 8771, 8772
    replay = start_server(replay_port, [], tag="replay")
    tiny = start_server(live_port, ["--tiny"], tag="live-tiny")
    try:
        results["servers"]["replay"] = health(replay_port)
        results["servers"]["live_tiny"] = health(live_port)

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1560, "height": 1000},
                                    device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{replay_port}/", wait_until="load")
            page.wait_for_function("window.__demo && window.__demo.mode === 'replay'",
                                   timeout=20000)
            caveat = page.inner_text("#caveat").lower()
            check("caveat banner visible", "research demo" in caveat, caveat[:80])
            n_ep = page.evaluate("window.__demo.catalog.length")
            check("catalogue loaded", n_ep == 26, f"{n_ep} episodes")
            shot(page, "01-replay-loaded.png")

            # ---- episode 6 = barge-in (Python switch), gate on --------------
            page.select_option("#episode", "6")
            page.click("#loadBtn")
            page.wait_for_function(
                "window.__demo.meta && window.__demo.meta.id === 6", timeout=15000)
            page.click("#playBtn")
            page.wait_for_function(
                "document.getElementById('bargeBtn').classList.contains('armed')",
                timeout=40000)
            shot(page, "02-mid-generation-awaiting-barge.png")
            await_tick = page.evaluate("window.__demo.frames.length")
            meta = page.evaluate("window.__demo.meta")
            check("paused just before the interruption",
                  await_tick == meta["arrival_tick"],
                  f"cursor tick {await_tick} == arrival {meta['arrival_tick']}")

            page.click("#bargeBtn")
            page.wait_for_function("window.__demo.frames.some(f => f.cross)",
                                   timeout=30000)
            shot(page, "03-probe-crossing.png")
            page.wait_for_function(
                "window.__demo.markers.firstPost !== null", timeout=30000)
            time.sleep(0.35)  # let the pivot row + flash paint
            shot(page, "04-pivot.png")

            markers = page.evaluate("window.__demo.markers")
            frames = page.evaluate("window.__demo.frames")
            meta = page.evaluate("window.__demo.meta")
            dom = {
                "pivotLat": page.inner_text("#pivotLat"),
                "lead": page.inner_text("#leadTicks"),
                "crossTick": page.inner_text("#crossTick"),
                "probeVal": page.inner_text("#probeVal"),
                "flash": page.inner_text("#pivotFlash"),
            }
            results["replay_run"] = {"meta": meta, "markers": markers,
                                     "dom": dom, "frames": len(frames)}

            cross = markers["probeCross"]
            first_post = markers["firstPost"]
            check("probe crossing recorded", cross is not None, f"tick {cross}")
            check("first post-event emission recorded", first_post is not None,
                  f"tick {first_post}")
            check("probe crosses BEFORE the emitted pivot", cross < first_post,
                  f"{cross} < {first_post} (lead {first_post - cross} ticks)")
            check("lead matches the recorded phase-4 lead",
                  meta["probe_lead_ticks"] == first_post - cross,
                  f"{meta['probe_lead_ticks']} vs {first_post - cross}")
            check("pivot lands on the interruption's last tick (sub-tick)",
                  first_post == meta["mid_event"]["end"],
                  f"{first_post} == {meta['mid_event']['end']}")
            check("zero extra ticks after the interruption ends",
                  meta["pivot_latency_from_event_end_ticks"] == 0,
                  meta["pivot_latency_from_event_end_ticks"])
            check("DOM shows 0-tick pivot latency", dom["pivotLat"].startswith("0 "),
                  dom["pivotLat"])

            at_cross = next(f for f in frames if f["tick"] == cross)
            before = next((f for f in frames if f["tick"] == cross - 1), None)
            check("probe score >= 0.5 at the crossing tick",
                  at_cross["probe"] >= 0.5, at_cross["probe"])
            check("probe score < 0.5 on the tick before",
                  before is not None and before["probe"] < 0.5,
                  before["probe"] if before else None)
            check("no probe crossing earlier than the recorded tick",
                  not [f for f in frames if f["tick"] < cross and f["probe"] >= 0.5])
            pivot_row = [f for f in frames if f["tick"] == first_post and f["out"]]
            check("pivot frame carries an emitted token", bool(pivot_row),
                  pivot_row[0]["out"] if pivot_row else None)
            check("pivot frame role switched to gen_b",
                  bool(pivot_row) and pivot_row[0]["role"] == "gen_b",
                  pivot_row[0]["role"] if pivot_row else None)
            n_log_rows = page.evaluate(
                "document.querySelectorAll('#log tbody tr').length")
            check("event log filled with tick rows", n_log_rows >= len(frames) - 2,
                  f"{n_log_rows} rows")

            # ---- live tiny runtime: typed injection -------------------------
            page.goto(f"http://127.0.0.1:{live_port}/", wait_until="load")
            page.wait_for_function("window.__demo && window.__demo.mode === 'live'",
                                   timeout=30000)
            shot(page, "05-live-loaded.png")
            check("live runtime reachable",
                  results["servers"]["live_tiny"]["mode"] == "live",
                  results["servers"]["live_tiny"]["probe_source"])
            page.click("#playBtn")
            page.wait_for_function(
                "window.__demo.frames.some(f => f.channel === 'gen')", timeout=90000)
            page.click("#pauseBtn")
            page.fill("#factinput", "Boarding update: proceed to gate J23 now.")
            page.click("#injectBtn")
            page.click("#playBtn")
            try:
                page.wait_for_function(
                    "window.__demo.markers.firstPost !== null", timeout=120000)
            except Exception:
                diag = page.evaluate(
                    "({frames: window.__demo.frames.slice(-6),"
                    "  n: window.__demo.frames.length,"
                    "  markers: window.__demo.markers,"
                    "  roles: window.__demo.frames.reduce((a,f)=>(a[f.role]=(a[f.role]||0)+1,a),{})})")
                results["live_diag"] = diag
                log(json.dumps(diag)[:1500])
                shot(page, "06-live-timeout.png")
                raise
            time.sleep(0.35)
            shot(page, "06-live-typed-pivot.png")
            lmark = page.evaluate("window.__demo.markers")
            lframes = page.evaluate("window.__demo.frames")
            lsum = page.evaluate("window.__demo.summary || null")
            event_frames = [f for f in lframes if f["channel"] == "event"]
            gen_after = [f for f in lframes
                         if f["channel"] == "gen" and f["role"] == "gen_b"]
            results["live_run"] = {"markers": lmark, "summary": lsum,
                                   "event_frames": len(event_frames),
                                   "gen_b_frames": len(gen_after)}
            check("typed fact streamed into the event channel",
                  len(event_frames) > 26, f"{len(event_frames)} event ticks")
            check("live pivot recorded", lmark["firstPost"] is not None,
                  lmark["firstPost"])
            check("live pivot on the event's last tick",
                  lmark["firstPost"] == lmark["eventEnd"],
                  f"{lmark['firstPost']} == {lmark['eventEnd']}")
            check("live probe crossed before the pivot",
                  lmark["probeCross"] is not None
                  and lmark["probeCross"] < lmark["firstPost"],
                  f"{lmark['probeCross']} < {lmark['firstPost']}")
            check("live generation resumed after the pivot",
                  len(gen_after) > 0, f"{len(gen_after)} gen_b ticks")

            browser.close()
    finally:
        for proc in (replay, tiny):
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()

    results["ok"] = ok
    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (OUT / "qa-results.json").write_text(json.dumps(results, indent=1))
    log(f"overall: {'PASS' if ok else 'FAIL'}")
    log(f"results -> {OUT / 'qa-results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
