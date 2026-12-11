#!/usr/bin/env python3
"""Headless QA for the Phase 7 ultra-minimal live UI.

Runs against the already-running demo service (no second model copy is
started), so it can be pointed at the systemd instance:

    python scripts/qa_phase7_playwright.py --phase core
    python scripts/qa_phase7_playwright.py --phase silent

What is asserted
  * /health returns 200 in live mode; the page itself returns 200.
  * the top status pill reads "LIVE · Qwen3.5-2B" with the pulsing dot.
  * the first preset auto-starts within ~2 s of load and the page streams
    tokens into the single centre box.
  * all three presets start a run (Story + Barge-In, Watch Server Logs,
    Silent Monitor).
  * a typed mid-stream interruption lands as an inline highlighted marker
    and the pivot is marked inline in the same stream.
  * the thin interruption-probe meter moves.
  * the catalogue still exposes all four live scenarios.
  * zero console errors and zero page errors.

Screenshots: reports/phase7-ui-qa/
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase7-ui-qa"
WAIT_MS = 480_000  # CPU model ticks are seconds each; generous ceiling


def log(msg: str) -> None:
    print(f"[qa7] {msg}", flush=True)


def http_status(url: str) -> int:
    with urllib.request.urlopen(url, timeout=20) as r:
        return int(r.status)


def health(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/health", timeout=20) as r:
        return json.loads(r.read().decode())


def load_results() -> dict:
    path = OUT / "qa-results.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {},
            "screenshots": [], "console_errors": [], "phases": []}


class QA:
    def __init__(self, base: str, phase: str):
        self.base = base
        self.phase = phase
        self.results = load_results()
        self.ok = True

    def check(self, name: str, cond, detail=None) -> bool:
        self.results["checks"][name] = {"ok": bool(cond), "detail": detail}
        log(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
        self.ok = self.ok and bool(cond)
        return bool(cond)

    def shot(self, page, name: str) -> None:
        path = OUT / name
        page.screenshot(path=str(path), full_page=False)
        rel = str(path.relative_to(ROOT))
        if rel not in self.results["screenshots"]:
            self.results["screenshots"].append(rel)
        log(f"shot {name}")

    def wait(self, page, expr: str, timeout: int = WAIT_MS) -> bool:
        try:
            page.wait_for_function(expr, timeout=timeout)
            return True
        except Exception as exc:  # noqa: BLE001 - recorded as a QA failure
            log(f"wait timed out: {expr[:90]} ({type(exc).__name__})")
            return False

    def save(self) -> None:
        self.results["ok"] = bool(
            all(c["ok"] for c in self.results["checks"].values()))
        self.results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if self.phase not in self.results.setdefault("phases", []):
            self.results["phases"].append(self.phase)
        (OUT / "qa-results.json").write_text(json.dumps(self.results, indent=1))
        log(f"overall so far: {'PASS' if self.results['ok'] else 'FAIL'}")
        log(f"results -> {OUT / 'qa-results.json'}")


def phase_core(qa: QA, page) -> None:
    # ---- status ----------------------------------------------------------
    got_live = qa.wait(
        page, "document.getElementById('statusPill').classList.contains('live')", 30000)
    pill_text = page.inner_text("#statusText")
    qa.check("status pill is LIVE", got_live and pill_text.startswith("LIVE"),
             pill_text)
    qa.check("status pill names the model", "Qwen3.5-2B" in pill_text, pill_text)
    qa.check("status dot pulses green",
             page.evaluate("getComputedStyle(document.querySelector"
                           "('#statusPill .dot')).backgroundColor") == "rgb(90, 209, 154)")

    # ---- layout ----------------------------------------------------------
    qa.check("exactly one stream box",
             page.evaluate("document.querySelectorAll('.stream-card').length") == 1)
    qa.check("no sidebars / aside panels",
             page.evaluate("document.querySelectorAll('aside').length") == 0)
    qa.check("three preset pills",
             page.evaluate("document.querySelectorAll('.preset').length") == 3)
    placeholder = page.get_attribute("#interruptInput", "placeholder")
    qa.check("input placeholder is mid-stream interrupt",
             placeholder == "Type mid-stream to interrupt...", placeholder)
    qa.check("probe meter is inside the stream box",
             page.evaluate("!!document.querySelector('.stream-card .probe #probeFill')"))
    qa.check("only one status pill",
             page.evaluate("document.querySelectorAll('.pill').length") == 1)

    catalog = page.evaluate("window.__demo.catalog")
    slugs = sorted(c.get("scenario") for c in catalog if c.get("scenario"))
    qa.check("four live scenarios in catalogue",
             len(catalog) == 4 and len(set(slugs)) == 4, str(slugs))

    # ---- auto-start within ~2 s -----------------------------------------
    t0 = time.time()
    auto = qa.wait(page, "window.__demo.preset === 'story'", 2500)
    qa.check("first preset auto-starts on load", auto,
             f"after {time.time() - t0:.2f}s" if auto else "not within 2.5s")
    qa.check("auto-start run is playing",
             qa.wait(page, "window.__demo.running === true", 10000))
    qa.shot(page, "01-live-autostart.png")

    # ---- stream emits tokens (first model forward may warm up) -----------
    streamed = qa.wait(
        page, "window.__demo.frames.length >= 4 && "
              "document.getElementById('streamBody').innerText.trim().length > 0")
    qa.check("stream emits tokens", streamed,
             f"{page.evaluate('window.__demo.frames.length')} frames")
    qa.wait(page, "(document.querySelector('#streamBody .prompt') "
                  "?.textContent || '').length > 25", 60000)
    qa.shot(page, "02-stream-tokens.png")

    # ---- typed interruption -> inline pivot marker ----------------------
    page.fill("#interruptInput", "Weather update: it is now 38 degrees and raining.")
    page.press("#interruptInput", "Enter")
    intr_visible = qa.wait(
        page, "!!document.querySelector('#streamBody .intr')")
    qa.check("typed interruption lands inline", intr_visible)
    pivoted = qa.wait(
        page, "!!document.querySelector('#streamBody .pivot') && "
              "window.__demo.markers.firstPost !== null")
    qa.check("model pivot is marked inline", pivoted,
             f"pivot tick {page.evaluate('window.__demo.markers.firstPost')}")
    intr_text = page.evaluate(
        "Array.from(document.querySelectorAll('#streamBody .intr .txt'))"
        ".map(e => e.textContent).join(' | ')")
    qa.check("interruption text is shown in the stream",
             "38 degrees" in intr_text, intr_text[:120])
    # let a couple of post-pivot tokens land so the shot shows the reaction
    qa.wait(page, "(window.__demo.done === true) || window.__demo.frames"
                  ".filter(f => f.channel === 'gen' && f.role === 'gen_b' "
                  "&& f.out).length >= 2", 180000)
    qa.shot(page, "03-injected-pivot.png")

    # ---- probe meter moves ----------------------------------------------
    series = page.evaluate("window.__demo.probeSeries")
    distinct = len({round(v, 3) for v in series})
    spread = (max(series) - min(series)) if series else 0.0
    width_pct = page.evaluate(
        "parseFloat(document.getElementById('probeFill').style.width) || 0")
    qa.check("probe values vary while streaming", distinct >= 3 and spread >= 0.1,
             f"n={len(series)} distinct={distinct} spread={spread:.2f}")
    qa.check("probe meter bar moves", width_pct > 25, f"{width_pct:.1f}%")
    qa.check("probe crossed during the interruption",
             page.evaluate("window.__demo.markers.probeCross !== null"))
    qa.shot(page, "04-probe-meter.png")

    # ---- Watch Server Logs preset ---------------------------------------
    page.click("#preset-logs")
    logs_started = qa.wait(page, "window.__demo.preset === 'logs' && "
                                 "window.__demo.running === true")
    qa.check("Watch Server Logs preset starts a run", logs_started)
    log_line = qa.wait(
        page, "window.__demo.frames.some(f => f.in_role === 'log_normal')")
    qa.check("log monitor streams a log line", log_line)
    if log_line:
        qa.wait(page, "(Array.from(document.querySelectorAll"
                      "('#streamBody .intr .txt')).map(e => e.textContent)"
                      ".join(' ')).includes('status=200')", 120000)
    log_text = page.evaluate(
        "Array.from(document.querySelectorAll('#streamBody .intr .txt'))"
        ".map(e => e.textContent).join(' ')")
    qa.check("log line text is visible in the stream",
             "worker-3" in log_text and "status=200" in log_text, log_text[:140])
    qa.shot(page, "05-logs-preset.png")

    # ---- Silent Monitor preset starts a run ------------------------------
    page.click("#preset-silent")
    silent_started = qa.wait(page, "window.__demo.preset === 'silent' && "
                                   "window.__demo.meta !== null")
    qa.check("Silent Monitor preset starts a run", silent_started)


def phase_silent(qa: QA, page) -> None:
    got_live = qa.wait(
        page, "document.getElementById('statusPill').classList.contains('live')", 30000)
    qa.check("status pill is LIVE (silent phase)", got_live,
             page.inner_text("#statusText"))

    qa.wait(page, "window.__demo.catalog.length === 4", 30000)
    page.click("#preset-silent")
    qa.check("Silent Monitor preset selected",
             qa.wait(page, "window.__demo.preset === 'silent'"))
    qa.check("Silent Monitor run is playing",
             qa.wait(page, "window.__demo.running === true"))

    quiet = qa.wait(
        page, "window.__demo.frames.filter(f => f.channel === 'gen' && "
              "f.role === 'idle').length >= 6")
    qa.check("silent monitor emits quiet ticks", quiet,
             f"{page.evaluate('window.__demo.frames.filter(f => f.role === \"idle\").length')} idle ticks")
    qa.check("idle ticks are visible as dots",
             page.evaluate("document.querySelectorAll('.idle-dot').length") > 0)
    qa.shot(page, "06-silent-monitor.png")

    anomaly = qa.wait(
        page, "window.__demo.frames.some(f => f.in_role === 'sensor_anomaly')")
    qa.check("silent monitor anomaly is injected", anomaly)
    reacted = qa.wait(
        page, "!!document.querySelector('#streamBody .pivot') && "
              "window.__demo.markers.firstPost !== null")
    qa.check("silent monitor reacts with an inline pivot", reacted)
    qa.wait(page, "(window.__demo.done === true) || window.__demo.frames"
                  ".filter(f => f.role === 'alert' && f.channel === 'gen' "
                  "&& f.out).length >= 1", 180000)
    qa.check("probe meter reacts to the anomaly",
             page.evaluate("window.__demo.probeSeries.some(v => v >= 0.5)"))
    qa.shot(page, "07-silent-pivot.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8770")
    ap.add_argument("--phase", choices=("warm", "core", "silent", "all"), default="all")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    qa = QA(base, "core" if args.phase == "all" else args.phase)

    # ---- service / page reachability ------------------------------------
    health_ok = False
    try:
        h = health(base)
        qa.results["health"] = h
        qa.check("service is live mode", h.get("mode") == "live", h.get("mode"))
        qa.check("probe comes from the checkpoint",
                 "checkpoint" in str(h.get("probe_source", "")),
                 h.get("probe_source"))
        health_ok = True
    except Exception as exc:  # noqa: BLE001
        qa.check("service is live mode", False, repr(exc))
    try:
        qa.check("page returns 200", http_status(base + "/") == 200)
    except Exception as exc:  # noqa: BLE001
        qa.check("page returns 200", False, repr(exc))

    console_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 950},
                                device_scale_factor=1)
        page.on("console", lambda m: console_errors.append(
            f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"))

        page.goto(base + "/", wait_until="load")
        qa.wait(page, "window.__demo && window.__demo.mode === 'live'", 60000)

        if args.phase == "warm":
            qa.check("status pill is LIVE",
                     qa.wait(page, "document.getElementById('statusPill')"
                                   ".classList.contains('live')", 30000))
            qa.check("first preset auto-starts on load",
                     qa.wait(page, "window.__demo.preset === 'story'", 2500))
            qa.check("model warm: stream emitted frames",
                     qa.wait(page, "window.__demo.frames.length >= 2"))
        elif args.phase in ("core", "all"):
            phase_core(qa, page)
        if args.phase == "silent":
            phase_silent(qa, page)

        qa.check("zero console/page errors", not console_errors,
                 "; ".join(console_errors[:5]))
        browser.close()

    qa.results["console_errors"] = sorted(
        set(qa.results.get("console_errors", []) + console_errors))
    qa.save()
    return 0 if qa.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
