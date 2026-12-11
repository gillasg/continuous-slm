"""FastAPI demo server: one WebSocket per viewer, one tick per message.

    python -m continuous_slm.demo --port 8770 --replay reports/replay-phase4-openended.json

Endpoints
    GET /            the single self-contained page (no CDN, no build step)
    GET /health      service + runtime info
    GET /api/catalog episode list (JSON)
    GET /api/episode/{id} full playable timeline (JSON)
    WS  /ws          frame stream + controls

Frame protocol (server -> client)
    {"type":"catalog", ...}                     runtime + episode catalogue
    {"type":"meta", "meta":{...}}               loaded episode metadata
    {"type":"tick", "frame":{tick,channel,role,in,out,probe,cross,...}}
    {"type":"awaiting_barge", "tick":n}         paused just before an interruption
    {"type":"done", "summary":{...}}
    {"type":"error", "message":"..."}

Controls (client -> server): hello, load, play, pause, speed, step, barge, reset.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

BASE_PERIOD_MS = 220.0
STATIC_DIR = Path(__file__).resolve().parent / "static"

CAVEAT = (
    "Research demo, not a product. Phase 6 live weights: Qwen3.5-2B-Base + "
    "rank-16 LoRA + dual-channel stream adapter, served live (ticks arrive "
    "as computed, slower than real time; device/dtype are reported by "
    "/health). Silence, recipe and probe numbers "
    "are measured in reports/phase6-live-brain.md; the lexical rubric cannot "
    "judge topical correctness."
)


class Session:
    """Playback / streaming state for one WebSocket viewer."""

    def __init__(self, runtime, episode_id: int = 0):
        self.runtime = runtime
        self.episode_id = int(episode_id)
        self.mode = runtime.mode
        self.timeline = None
        self.meta = {}
        self.cursor = 0
        self.playing = False
        self.speed = 1.0
        self.gate_at_interruption = True
        self._gate_passed = False
        self.live = None
        self._live_request = None

    # -- replay ------------------------------------------------------------
    def load(self, episode_id: int | None = None) -> dict:
        if episode_id is not None:
            self.episode_id = int(episode_id)
        self.playing = False
        self.cursor = 0
        self._gate_passed = False
        if self.mode == "replay":
            self.timeline = self.runtime.build(self.episode_id)
            self.meta = dict(self.timeline["meta"])
        else:
            self.live = self.runtime.new_session(self.episode_id)
            self.live.start(self._live_request)
            self.meta = {
                "id": self.episode_id,
                "category": self.runtime.catalog()[self.episode_id]["category"],
                "subtype": self.runtime.catalog()[self.episode_id]["subtype"],
                "seed": self.runtime.catalog()[self.episode_id]["seed"],
                "mode": self.mode,
                "probe_source": self.runtime.probe_source,
                "probe_threshold": 0.5,
                "probe_cross_tick": None,
                "probe_lead_ticks": None,
                "mid_event": None,
                "arrival_tick": None,
                "first_post_event_emission_tick": None,
                "pivot_latency_from_event_end_ticks": None,
                "pass": None,
                "score": {},
                "gen_texts": {},
                "events": [],
                "ticks": None,
                "false_alarms": 0,
            }
        return self.meta

    def _gate_tick(self) -> int | None:
        if self.mode != "replay" or not self.gate_at_interruption:
            return None
        arrival = self.meta.get("arrival_tick")
        mid = self.meta.get("mid_event") or {}
        if arrival is None or not self.meta.get("probe_cross_tick"):
            return None
        if mid.get("role") not in ("fact_update", "barge_in", "sensor_anomaly"):
            return None
        return int(arrival)

    def next_frame(self) -> dict | None:
        if self.mode == "replay":
            if self.timeline is None:
                self.load()
            frames = self.timeline["frames"]
            if self.cursor >= len(frames):
                return None
            frame = frames[self.cursor]
            self.cursor += 1
            return frame
        if self.live is None:
            self.load()
        return self.live.step()

    def finished(self) -> bool:
        if self.mode == "replay":
            return self.timeline is not None and self.cursor >= len(self.timeline["frames"])
        return bool(self.live and self.live.done)

    def summary(self) -> dict:
        if self.mode == "replay":
            return {
                "mode": self.mode,
                "ticks": self.meta.get("ticks"),
                "probe_cross_tick": self.meta.get("probe_cross_tick"),
                "first_post_event_emission_tick": self.meta.get(
                    "first_post_event_emission_tick"),
                "pivot_latency_from_event_end_ticks": self.meta.get(
                    "pivot_latency_from_event_end_ticks"),
                "probe_lead_ticks": self.meta.get("probe_lead_ticks"),
                "probe_source": self.meta.get("probe_source"),
                "arrival_tick": self.meta.get("arrival_tick"),
                "pass": self.meta.get("pass"),
            }
        return self.live.summary()

    # -- controls ----------------------------------------------------------
    def script(self, name: str | None = None) -> dict:
        if self.mode == "replay":
            return {"type": "info", "message": "scripts run in live mode only"}
        if self.live is None:
            self.load()
        return self.live.arm_script(name or "")

    def barge(self, text: str | None = None, role: str = "fact_update") -> dict:
        if self.mode == "replay":
            arrival = self.meta.get("arrival_tick")
            if arrival is None:
                return {"type": "info", "message": "this episode has no interruption"}
            if self.cursor < int(arrival):
                skipped = int(arrival) - self.cursor
                self.cursor = int(arrival)
                self._gate_passed = True
            return {"type": "info", "message": "interruption delivered",
                    "tick": self.cursor}
        if self.live is None:
            self.load()
        tick = self.live.inject(text or "", role=role or "fact_update")
        return {"type": "info", "message": "event queued", "tick": tick}


def create_app(runtime, caveat: str = CAVEAT, replay_path: str | None = None,
               metrics_path: str | None = None) -> FastAPI:
    app = FastAPI(title="continuous-slm live demo", docs_url=None, redoc_url=None)

    def _page() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(_page())

    @app.get("/health")
    async def health():
        return JSONResponse({
            "ok": True,
            "mode": runtime.mode,
            "ckpt": getattr(runtime, "ckpt", None),
            "model_id": getattr(runtime, "model_id", None),
            "device": getattr(runtime, "device", None),
            "dtype": getattr(runtime, "dtype", None),
            "probe_source": runtime.probe_source,
            "episodes": len(runtime.catalog()),
            "replay": replay_path,
            "metrics": metrics_path,
            "ts": time.time(),
        })

    @app.get("/api/catalog")
    async def catalog():
        return JSONResponse({"mode": runtime.mode,
                             "probe_source": runtime.probe_source,
                             "caveat": caveat,
                             "catalog": runtime.catalog()})

    @app.get("/api/episode/{episode_id}")
    async def episode(episode_id: int):
        if runtime.mode != "replay":
            return JSONResponse({"error": "only available in replay mode"}, status_code=404)
        return JSONResponse(runtime.build(episode_id))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        sess = Session(runtime)
        ticker: asyncio.Task | None = None

        async def send(payload: dict) -> None:
            await sock.send_text(json.dumps(payload))

        async def emit_loop() -> None:
            last_err = None
            try:
                while True:
                    if not sess.playing:
                        await asyncio.sleep(0.03)
                        continue
                    gate = sess._gate_tick()
                    if gate is not None and not sess._gate_passed and sess.cursor >= gate:
                        sess._gate_passed = True
                        sess.playing = False
                        await send({"type": "awaiting_barge", "tick": sess.cursor})
                        continue
                    t0 = time.perf_counter()
                    if sess.mode == "live":
                        # Model steps block for seconds on CPU; keep the
                        # event loop (and this socket) responsive.
                        frame = await asyncio.to_thread(sess.next_frame)
                    else:
                        frame = sess.next_frame()
                    if frame is None:
                        sess.playing = False
                        await send({"type": "done", "summary": sess.summary()})
                        continue
                    frame["server_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    await send({"type": "tick", "frame": frame})
                    if sess.finished():
                        sess.playing = False
                        await send({"type": "done", "summary": sess.summary()})
                        continue
                    period = max(8.0, BASE_PERIOD_MS / max(0.05, sess.speed))
                    await asyncio.sleep(period / 1000.0)
            except (WebSocketDisconnect, RuntimeError) as exc:  # client went away
                last_err = exc
            except asyncio.CancelledError:
                raise
            finally:
                if last_err is not None:
                    return

        ticker = asyncio.create_task(emit_loop())
        try:
            while True:
                raw = await sock.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await send({"type": "error", "message": "bad json"})
                    continue
                kind = msg.get("type")
                if kind == "hello":
                    await send({"type": "catalog", "mode": runtime.mode,
                                "probe_source": runtime.probe_source,
                                "caveat": caveat,
                                "catalog": runtime.catalog()})
                elif kind == "load":
                    if sess.mode == "live":
                        meta = await asyncio.to_thread(sess.load, msg.get("id"))
                    else:
                        meta = sess.load(msg.get("id"))
                    sess.gate_at_interruption = bool(msg.get("gate", True))
                    await send({"type": "meta", "meta": meta})
                elif kind == "play":
                    if msg.get("speed"):
                        sess.speed = float(msg["speed"])
                    sess.playing = True
                elif kind == "pause":
                    sess.playing = False
                elif kind == "speed":
                    sess.speed = float(msg.get("speed", 1.0))
                elif kind == "step":
                    if sess.mode == "live":
                        frame = await asyncio.to_thread(sess.next_frame)
                    else:
                        frame = sess.next_frame()
                    if frame is None:
                        await send({"type": "done", "summary": sess.summary()})
                    else:
                        await send({"type": "tick", "frame": frame})
                elif kind == "barge":
                    # inject() takes the runtime lock held by a running step;
                    # never block the event loop on it.
                    if sess.mode == "live":
                        info = await asyncio.to_thread(
                            sess.barge, msg.get("text"), msg.get("role", "fact_update"))
                    else:
                        info = sess.barge(msg.get("text"), role=msg.get("role", "fact_update"))
                    await send(info)
                    sess._gate_passed = True
                    sess.playing = bool(msg.get("play", True))
                elif kind == "script":
                    if sess.mode == "live":
                        info = await asyncio.to_thread(sess.script, msg.get("name"))
                    else:
                        info = sess.script(msg.get("name"))
                    await send(info)
                    sess.playing = bool(msg.get("play", True))
                elif kind == "reset":
                    meta = sess.load()
                    await send({"type": "meta", "meta": meta})
                else:
                    await send({"type": "error", "message": f"unknown type {kind!r}"})
        except WebSocketDisconnect:
            pass
        finally:
            if ticker is not None:
                ticker.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await ticker

    return app
