"""Deterministic continuous-stream benchmark episode generator (Phase 1).

Each episode is a 50-100 tick simulated sensory stream at a nominal 10 Hz.
Per tick the stream is an 8-dim feature vector (see ``FEATURE_NAMES``).
Labels are produced by a single explicit rule applied to latent event
masks / feature thresholds, so composite labels are correct by
construction and can be re-derived from the features alone:

- ``act`` at tick ``t`` iff channel B spikes at ``t`` and channel A spiked
  at some tick in ``[t - window, t - 1]`` (ordered A...B composite).
  A or B alone is ``idle``.
- ``alert`` at tick ``t`` iff the sustained-energy channel is high
  (>= 0.6) at ticks ``t-2, t-1, t`` (three consecutive ticks).
- Priority when both fire at the same tick: ``alert`` > ``act`` > ``idle``.
  The placer separates alert runs from A/B spikes, so this priority is a
  documented tie-break, not an exercised ambiguity in generated data.
- Periodic pulses (every 6-10 ticks, amplitude 0.4 on their own channel),
  decoy singletons (amplitude ~0.95 on a decoy channel) and 1-2 tick
  energy blips are distractors: they never change the label by themselves.

Seeds are disjoint by split: train ``[0, TRAIN_N)``, val
``[100_000, 100_000 + VAL_N)``, test ``[200_000, 200_000 + TEST_N)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = (
    "bg",                # background level (slow walk + noise)
    "chan_a",            # composite first element
    "chan_b",            # composite second element (completes `act`)
    "pulse",             # periodic-pulse distractor channel
    "decoy",             # decoy-singleton distractor channel
    "sustained_energy",  # high during alert runs and short energy blips
    "broadband",         # derived confounder: mixes all channels
    "hf_noise",          # pure high-frequency noise distractor
)
FEATURE_DIM = len(FEATURE_NAMES)
IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

IDLE, ACT, ALERT = 0, 1, 2
LABEL_NAMES = ("idle", "act", "alert")

SPIKE_THRESHOLD = 0.6
DEFAULT_WINDOW = 12

TRAIN_SEED_START = 0
VAL_SEED_START = 100_000
TEST_SEED_START = 200_000


@dataclass
class Episode:
    features: np.ndarray          # (T, FEATURE_DIM) float32
    labels: np.ndarray            # (T,) int64, values in {0, 1, 2}
    seed: int
    ticks: int
    period: int
    window: int
    pulse_phase: int
    events: list = field(default_factory=list)  # latent placements, for audit/tests

    def __post_init__(self) -> None:
        assert self.features.shape == (self.ticks, FEATURE_DIM)
        assert self.labels.shape == (self.ticks,)


def labels_from_masks(a_mask: np.ndarray, b_mask: np.ndarray,
                      sustained_mask: np.ndarray, window: int) -> np.ndarray:
    """The single labelling rule. Masks are boolean per-tick arrays."""
    t_count = len(a_mask)
    labels = np.full(t_count, IDLE, dtype=np.int64)
    last_a = -10**9
    for t in range(t_count):
        if a_mask[t]:
            last_a = t
        is_act = bool(b_mask[t]) and (t - window <= last_a < t)
        is_alert = t >= 2 and bool(
            sustained_mask[t] and sustained_mask[t - 1] and sustained_mask[t - 2]
        )
        if is_alert:
            labels[t] = ALERT
        elif is_act:
            labels[t] = ACT
    return labels


def labels_from_features(features: np.ndarray, window: int = DEFAULT_WINDOW) -> np.ndarray:
    """Re-derive labels from the feature matrix alone (threshold rule)."""
    a_mask = features[:, IDX["chan_a"]] > SPIKE_THRESHOLD
    b_mask = features[:, IDX["chan_b"]] > SPIKE_THRESHOLD
    s_mask = features[:, IDX["sustained_energy"]] > SPIKE_THRESHOLD
    return labels_from_masks(a_mask, b_mask, s_mask, window)


class _Placer:
    """Places special events (A/B spikes, alert runs, energy blips) with
    mutual separation so each placed pattern is unambiguous."""

    def __init__(self, rng: np.random.Generator, ticks: int, gap: int = 3):
        self.rng = rng
        self.ticks = ticks
        self.gap = gap
        self.occupied: list[tuple[int, int]] = []  # [start, end) special intervals

    def place(self, length: int) -> int | None:
        for _ in range(80):
            start = int(self.rng.integers(1, self.ticks - length))
            end = start + length
            if all(end + self.gap <= s or start >= e + self.gap
                   for s, e in self.occupied):
                self.occupied.append((start, end))
                return start
        return None


def _complementary_within(tick: int, kind: str, a_ticks: set, b_ticks: set,
                          window: int) -> bool:
    """True if placing `kind` at `tick` would (with existing opposite
    spikes) already complete an A...B pair -- used to keep placed
    singletons genuinely single."""
    if kind == "a":
        return any(tick < b <= tick + window for b in b_ticks)
    return any(tick - window <= a < tick for a in a_ticks)


def generate_episode(seed: int, window: int = DEFAULT_WINDOW,
                     ticks: int | None = None) -> Episode:
    """Generate one episode. Deterministic in `seed`: retries (needed only
    if placement fails to yield both an `act` and an `alert`) draw from
    ``default_rng([seed, attempt])``, so the nominal seed alone identifies
    the episode and split seed ranges stay exactly as documented."""
    for attempt in range(30):
        rng = np.random.default_rng([seed, attempt])
        ep = _generate_once(rng, window=window, ticks=ticks)
        if (ep.labels == ACT).any() and (ep.labels == ALERT).any():
            ep.seed = seed
            return ep
    raise RuntimeError(f"could not place a valid episode for seed={seed}")


def _generate_once(rng: np.random.Generator, window: int,
                   ticks: int | None) -> Episode:
    total = int(ticks) if ticks is not None else int(rng.integers(50, 101))
    placer = _Placer(rng, total)
    a_ticks: set[int] = set()
    b_ticks: set[int] = set()
    events: list[dict] = []

    # Composite pairs: A, then B 2..10 ticks later (inside the window).
    for _ in range(int(rng.integers(1, 4))):
        a = placer.place(1)
        if a is None:
            continue
        gap = int(rng.integers(2, 11))
        b = a + gap
        if b >= total - 1 or placer.place(1) is None:
            # placer.place advanced occupancy; b position check below is
            # re-done deterministically, so only record the pair if the
            # intended B tick is free of specials (gap >= placer gap).
            placer.occupied.pop()
            continue
        # Roll back the random B placement and pin B at a+gap instead:
        placer.occupied.pop()
        if any(s - 1 <= b < e + 1 for s, e in placer.occupied if s != a):
            continue
        placer.occupied.append((b, b + 1))
        a_ticks.add(a)
        b_ticks.add(b)
        events.append({"type": "pair", "a_tick": a, "b_tick": b})

    # Singletons: A or B spikes that must NOT complete a pair.
    for _ in range(int(rng.integers(2, 6))):
        kind = "a" if rng.random() < 0.5 else "b"
        tick = placer.place(1)
        if tick is None:
            continue
        if _complementary_within(tick, kind, a_ticks, b_ticks, window):
            placer.occupied.pop()
            continue
        (a_ticks if kind == "a" else b_ticks).add(tick)
        events.append({"type": "singleton", "kind": kind, "tick": tick})

    # Alert runs: sustained energy high for 3-5 ticks.
    sustained = np.zeros(total, dtype=bool)
    for _ in range(int(rng.integers(1, 3))):
        length = int(rng.integers(3, 6))
        start = placer.place(length)
        if start is None:
            continue
        sustained[start:start + length] = True
        events.append({"type": "alert_run", "start": start,
                       "end": start + length})

    # Energy blips: sustained channel high for only 1-2 ticks (idle).
    for _ in range(int(rng.integers(1, 4))):
        length = int(rng.integers(1, 3))
        start = placer.place(length)
        if start is None:
            continue
        sustained[start:start + length] = True
        events.append({"type": "energy_blip", "start": start,
                       "end": start + length})

    # Distractors: periodic pulses + decoys (any tick; label-neutral).
    period = int(rng.integers(6, 11))
    phase = int(rng.integers(0, period))
    pulse_mask = np.array([(t - phase) % period == 0 for t in range(total)])
    decoy_mask = np.zeros(total, dtype=bool)
    for t in rng.integers(0, total, size=int(rng.integers(2, 7))):
        decoy_mask[int(t)] = True

    # Feature matrix.
    noise = rng.normal(0.0, 0.05, size=(total, FEATURE_DIM))
    walk_period = float(rng.uniform(25.0, 60.0))
    walk_phase = float(rng.uniform(0.0, 6.28))
    tt = np.arange(total)
    bg = 0.12 + 0.03 * np.sin(2 * np.pi * tt / walk_period + walk_phase) \
        + rng.normal(0.0, 0.02, size=total)
    feats = noise.astype(np.float64)
    feats[:, IDX["bg"]] = bg
    for t in a_ticks:
        feats[t, IDX["chan_a"]] += 1.0
    for t in b_ticks:
        feats[t, IDX["chan_b"]] += 1.0
    feats[pulse_mask, IDX["pulse"]] += 0.4
    feats[decoy_mask, IDX["decoy"]] += 0.95
    feats[sustained, IDX["sustained_energy"]] += 0.9
    feats[:, IDX["broadband"]] = (
        0.6 * bg
        + 0.35 * (feats[:, IDX["chan_a"]] + feats[:, IDX["chan_b"]]
                  + 0.4 * feats[:, IDX["pulse"]] + feats[:, IDX["decoy"]]
                  + feats[:, IDX["sustained_energy"]])
        + rng.normal(0.0, 0.04, size=total)
    )
    feats[:, IDX["hf_noise"]] = rng.normal(0.0, 0.09, size=total)
    features = feats.astype(np.float32)

    a_mask = np.zeros(total, dtype=bool)
    b_mask = np.zeros(total, dtype=bool)
    for t in a_ticks:
        a_mask[t] = True
    for t in b_ticks:
        b_mask[t] = True
    labels = labels_from_masks(a_mask, b_mask, sustained, window)
    return Episode(features=features, labels=labels, seed=-1, ticks=total,
                   period=period, window=window, pulse_phase=phase,
                   events=events)


def make_split(n: int, seed_start: int, window: int = DEFAULT_WINDOW) -> list[Episode]:
    return [generate_episode(seed_start + i, window=window) for i in range(n)]


def seed_range(seed_start: int, n: int) -> set[int]:
    return set(range(seed_start, seed_start + n))


def splits_are_disjoint(train_n: int, val_n: int, test_n: int) -> bool:
    train = seed_range(TRAIN_SEED_START, train_n)
    val = seed_range(VAL_SEED_START, val_n)
    test = seed_range(TEST_SEED_START, test_n)
    return not (train & val) and not (train & test) and not (val & test)
