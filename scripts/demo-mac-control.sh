#!/bin/sh
# MacBook-side start/stop control for the live demo (Apple Silicon MPS).
# Invoked on the Mac by scripts/lattice-mac-demo (Lattice Start/Stop).
#   demo-mac-control.sh start|stop|status
# The demo binds 127.0.0.1:8770 only (loopback; never 0.0.0.0) and runs
# detached under nohup with its pid in logs/demo.pid. Stdout stays short:
# Lattice surfaces the tail of it on the card action result.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
PORT="${CONTINUOUS_SLM_DEMO_PORT:-8770}"
DTYPE="${CS_DEMO_DTYPE:-bfloat16}"
LOG="$ROOT/logs/demo.log"
PIDFILE="$ROOT/logs/demo.pid"
HEALTH="http://127.0.0.1:$PORT/health"

health_ok() {
    curl -fsS -m 3 "$HEALTH" >/dev/null 2>&1
}

port_pid() {
    # PID listening on the demo port (empty when free).
    lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -n 1 || true
}

cmd_start() {
    if health_ok; then
        echo "continuous-slm demo already healthy on 127.0.0.1:$PORT"
        curl -fsS -m 3 "$HEALTH"
        echo
        return 0
    fi
    if [ -n "$(port_pid)" ]; then
        echo "port $PORT is already in use by pid $(port_pid)" >&2
        return 1
    fi
    mkdir -p "$ROOT/logs"
    PYTHONPATH="$ROOT/src" PYTHONUNBUFFERED=1 nohup "$PY" -m continuous_slm.demo \
        --host 127.0.0.1 --port "$PORT" --live \
        --ckpt "$ROOT/checkpoints/phase6" \
        --model-id Qwen/Qwen3.5-2B-Base \
        --device mps --dtype "$DTYPE" \
        >"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    echo "started continuous-slm demo pid $(cat "$PIDFILE") device=mps dtype=$DTYPE (loading model...)"
    # Model load can take a while on first start; the Lattice action
    # timeout is 120s, so poll at most ~100s and report honestly either way.
    i=0
    while [ "$i" -lt 50 ]; do
        if health_ok; then
            curl -fsS -m 3 "$HEALTH"
            echo
            return 0
        fi
        kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
        sleep 2
        i=$((i + 1))
    done
    if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "demo process still loading (pid $(cat "$PIDFILE")); see logs/demo.log"
        return 0
    fi
    echo "demo failed to start; last log lines:" >&2
    tail -n 20 "$LOG" >&2 || true
    return 1
}

cmd_stop() {
    pid=""
    if [ -f "$PIDFILE" ]; then
        pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    fi
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        pid="$(port_pid)"
    fi
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        i=0
        while [ "$i" -lt 25 ] && kill -0 "$pid" 2>/dev/null; do
            sleep 0.2
            i=$((i + 1))
        done
        kill -9 "$pid" 2>/dev/null || true
        echo "stopped continuous-slm demo pid $pid"
    else
        echo "continuous-slm demo not running"
    fi
    rm -f "$PIDFILE"
    if [ -n "$(port_pid)" ]; then
        echo "port $PORT still in use by pid $(port_pid)" >&2
        return 1
    fi
    echo "port $PORT free"
}

cmd_status() {
    # Lattice remote-service status contract: exactly one JSON line with a
    # strict boolean `running`. running=true iff the demo process is alive
    # (pidfile pid or the pid listening on the port); `healthy` separately
    # reports the /health probe. Exit 0 in both states — the panel parses
    # the JSON field, never "the command ran" as "the service is running".
    pid=""
    if [ -f "$PIDFILE" ]; then
        cand="$(cat "$PIDFILE" 2>/dev/null || true)"
        case "$cand" in
            ''|*[!0-9]*) ;;
            *) if kill -0 "$cand" 2>/dev/null; then pid="$cand"; fi ;;
        esac
    fi
    if [ -z "$pid" ]; then
        pid="$(port_pid)"
    fi
    healthy=false
    if health_ok; then
        healthy=true
    fi
    if [ -n "$pid" ]; then
        printf '{"running": true, "pid": %s, "port": %s, "healthy": %s}\n' \
            "$pid" "$PORT" "$healthy"
    else
        printf '{"running": false, "pid": null, "port": %s, "healthy": false}\n' \
            "$PORT"
    fi
}

case "${1:-status}" in
    start) cmd_start ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
    *) echo "usage: demo-mac-control.sh start|stop|status" >&2; exit 2 ;;
esac
