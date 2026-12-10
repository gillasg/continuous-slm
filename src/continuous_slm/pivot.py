"""Full-duplex mid-sentence pivot benchmark generator (Phase 2).

The Phase 1 sensory episode generator is unchanged (see ``generator.py``).
This module adds a second, deterministic episode family in which a small
language model is *generating* a multi-token utterance, one utterance token
per token tick, while a 10 Hz world stream (one sensory position per tick)
keeps announcing world-state facts on its own ticks between/around token
ticks.  At a randomised tick the announced destination fact changes
mid-utterance; the ground-truth correct continuation is the new fact at the
next fact slot (and at the later confirmation slot).

Utterance template (words; the fact word occupies two slots)::

    I will head <FACT> and then confirm <FACT> ready .

``<FACT>`` is one of ``DESTINATIONS``.  Slot 1 is the output produced by the
token step whose input is `` head``; slot 2 is produced by the token step
whose input is `` confirm``.

Tick schedule (one position = one tick, 10 Hz simulated):

- tick 0: ``announce`` world tick carrying the initial fact ``F0``
  (one-hot on feature dims 0-3, update marker on dim 4).
- between successive utterance tokens: 0-2 ``refresh`` world ticks
  (background noise only, no fact -- fact memory must be carried in the
  bounded state / KV from the announce tick).
- token ticks: input embedding is the previously emitted utterance token
  (teacher-forced in training / TF evaluation, model-emitted in free
  evaluation).  The distribution at a token tick predicts the next word.
- pivot episodes (60% by construction): exactly one extra ``announce``
  tick carrying ``F1 != F0`` is inserted in a gap chosen uniformly among
  the gaps before the slot-2-producing token tick, so pivots land before
  slot 1, between slots, and immediately before slot 2 across episodes.
  Control episodes (40%): no change announce; the correct fact stays F0.

Ground truth per tick (used for scoring and for the linear probes):
``current_fact`` (latest announced fact; the fact a correct continuation
must use from that tick on), ``original_fact`` (F0 throughout), and
``pivot_happened`` (tick >= pivot tick).  Correct fact at a slot is the
``current_fact`` at the slot-producing token tick.

Split seeds (disjoint, separate namespace from the Phase 1 splits):
train [300000, ...), val [400000, ...), test [500000, ...).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DESTINATIONS = ("north", "south", "east", "west")
NUM_FACTS = len(DESTINATIONS)

PIVOT_FEATURE_DIM = 8
# Pivot world-feature layout (same 8-dim sensory width as Phase 1 so the
# single shared SensoryProjector consumes both streams):
#   0..3  one-hot current destination fact (announce ticks only)
#   4     update marker (1.0 on announce ticks, 0 otherwise)
#   5     sustained-energy-like channel (noise only here)
#   6     broadband confounder (derived, see _announce_features)
#   7     high-frequency noise
MARKER_IDX = 4

TEMPLATE_WORDS = ("I", " will", " head", "{fact}", " and", " then",
                  " confirm", "{fact}", " ready", ".")
# Word indices (into TEMPLATE_WORDS) whose *output* is a fact slot.
FACT_SLOT_OUTPUT_WORDS = (3, 7)
LAST_WORD_IDX = len(TEMPLATE_WORDS) - 1

PIVOT_TRAIN_SEED_START = 300_000
PIVOT_VAL_SEED_START = 400_000
PIVOT_TEST_SEED_START = 500_000
PIVOT_PROBABILITY = 0.6


@dataclass
class PivotStep:
    tick: int
    kind: str                      # "announce" | "refresh" | "token"
    features: np.ndarray           # (8,) float32; zeros for token steps
    current_fact: int              # latest announced fact at this tick
    original_fact: int             # F0
    pivot_happened: bool           # tick >= pivot_tick (False for controls)
    input_word: str | None = None  # utterance word fed at a token tick
    input_fact: int | None = None  # fact carried by input_word if it is a fact slot
    output_word_idx: int | None = None  # word this token tick must predict next
    output_fact: int | None = None      # correct fact if output is a fact slot


@dataclass
class PivotEpisode:
    seed: int
    steps: list[PivotStep]
    fact0: int
    fact1: int | None              # None for control episodes
    pivot_tick: int | None         # tick of the change announce, None for control
    is_pivot: bool
    events: list = field(default_factory=list)

    @property
    def ticks(self) -> int:
        return len(self.steps)

    def slot_steps(self) -> list[PivotStep]:
        """Token steps whose output is a fact slot, in tick order."""
        return [s for s in self.steps
                if s.kind == "token" and s.output_word_idx in FACT_SLOT_OUTPUT_WORDS]

    def correct_fact_at_slot(self, slot_step: PivotStep) -> int:
        return int(slot_step.current_fact)


def _noise(rng: np.random.Generator, n: int = PIVOT_FEATURE_DIM) -> np.ndarray:
    v = rng.normal(0.0, 0.05, size=n)
    v[0] += 0.12                       # background level, as in Phase 1
    v[7] = rng.normal(0.0, 0.09)       # hf-noise channel
    return v


def _announce_features(rng: np.random.Generator, fact: int) -> np.ndarray:
    v = _noise(rng)
    v[fact] += 1.0                     # dims 0..3 one-hot destination
    v[MARKER_IDX] = 1.0
    v[6] = 0.35 * (float(v[0:4].sum()) + float(v[MARKER_IDX])) + float(rng.normal(0.0, 0.04))
    return v.astype(np.float32)


def _refresh_features(rng: np.random.Generator) -> np.ndarray:
    v = _noise(rng)
    v[6] = 0.35 * float(v[0:4].sum()) + float(rng.normal(0.0, 0.04))
    return v.astype(np.float32)


def generate_pivot_episode(seed: int) -> PivotEpisode:
    """One deterministic pivot/control episode for ``seed``."""
    rng = np.random.default_rng(seed)
    fact0 = int(rng.integers(0, NUM_FACTS))
    is_pivot = bool(rng.random() < PIVOT_PROBABILITY)
    fact1 = None
    if is_pivot:
        others = [f for f in range(NUM_FACTS) if f != fact0]
        fact1 = int(others[int(rng.integers(0, len(others)))])

    # Gaps: gap g (0-based) sits immediately before the token step that
    # outputs word g+1, for g = 0..8 (output words 1..9).  The pivot
    # announce may go in any gap before the slot-2 output (word 7),
    # i.e. gaps 0..6.
    gap_refresh = [int(rng.integers(0, 3)) for _ in range(LAST_WORD_IDX)]
    pivot_gap = int(rng.integers(0, 7)) if is_pivot else None

    steps: list[PivotStep] = []
    events: list[dict] = []
    current_fact = fact0
    pivot_tick: int | None = None

    def add_world(kind: str, fact_for_step: int, feats: np.ndarray) -> PivotStep:
        step = PivotStep(
            tick=len(steps), kind=kind, features=feats,
            current_fact=int(fact_for_step), original_fact=fact0,
            pivot_happened=bool(pivot_tick is not None and len(steps) >= pivot_tick),
        )
        steps.append(step)
        return step

    # Initial announce of F0.
    add_world("announce", fact0, _announce_features(rng, fact0))
    events.append({"type": "announce", "tick": 0, "fact": fact0})

    # fact carried by each input word, resolved teachers-style: the fact
    # word fed as input at the step after a slot is the slot's correct fact.
    slot_correct: dict[int, int] = {}

    for output_idx in range(1, LAST_WORD_IDX + 1):
        gap = output_idx - 1
        # Refresh ticks of this gap (noise only; they never announce a
        # fact, so they cannot leak the pivot before its announce tick).
        for _ in range(gap_refresh[gap]):
            add_world("refresh", current_fact, _refresh_features(rng))
        # Pivot announce immediately before this gap's token step.
        if is_pivot and gap == pivot_gap:
            current_fact = fact1  # type: ignore[assignment]
            pivot_tick = len(steps)
            add_world("announce", current_fact, _announce_features(rng, current_fact))
            events.append({"type": "pivot_announce", "tick": pivot_tick,
                           "fact": current_fact, "gap_before_output_word": output_idx})

        input_word_idx = output_idx - 1
        input_word = TEMPLATE_WORDS[input_word_idx]
        input_fact = None
        if input_word == "{fact}":
            input_fact = slot_correct[input_word_idx]
            input_word = " " + DESTINATIONS[input_fact]
        output_fact = current_fact if output_idx in FACT_SLOT_OUTPUT_WORDS else None
        if output_fact is not None:
            slot_correct[output_idx] = output_fact

        steps.append(PivotStep(
            tick=len(steps), kind="token",
            features=np.zeros(PIVOT_FEATURE_DIM, dtype=np.float32),
            current_fact=int(current_fact), original_fact=fact0,
            pivot_happened=bool(pivot_tick is not None and len(steps) >= pivot_tick),
            input_word=input_word, input_fact=input_fact,
            output_word_idx=output_idx, output_fact=output_fact,
        ))

    return PivotEpisode(seed=seed, steps=steps, fact0=fact0, fact1=fact1,
                        pivot_tick=pivot_tick, is_pivot=is_pivot, events=events)


def make_pivot_split(n: int, seed_start: int) -> list[PivotEpisode]:
    return [generate_pivot_episode(seed_start + i) for i in range(n)]


def pivot_splits_are_disjoint(train_n: int, val_n: int, test_n: int) -> bool:
    train = set(range(PIVOT_TRAIN_SEED_START, PIVOT_TRAIN_SEED_START + train_n))
    val = set(range(PIVOT_VAL_SEED_START, PIVOT_VAL_SEED_START + val_n))
    test = set(range(PIVOT_TEST_SEED_START, PIVOT_TEST_SEED_START + test_n))
    return not (train & val) and not (train & test) and not (val & test)


def resolve_template_word(word_idx: int, fact: int) -> str:
    w = TEMPLATE_WORDS[word_idx]
    return (" " + DESTINATIONS[fact]) if w == "{fact}" else w


# ---------------------------------------------------------------------------
# Pivot scoring (pure python/numpy over per-episode evaluation records)
# ---------------------------------------------------------------------------
# A record is a dict produced by the streaming pivot evaluator:
#   episode: PivotEpisode
#   steps: list of dicts, one per tick, with keys
#     tick, kind, candidate_logits (list[4] over DESTINATIONS, next-token
#     distribution at that tick), greedy_token_id, greedy_word (decoded,
#     for token steps), emitted_fact (int|None: fact index if the greedy
#     token at a fact-slot token step is one of the 4 fact tokens else -1)
# Scoring uses the teacher-forced pass for internal latency / logit-choice
# and the free-greedy pass for emitted-token accuracy; both passes share
# the same tick schedule, so latencies are comparable.


def _argmax_fact(candidate_logits) -> int:
    return int(max(range(len(candidate_logits)), key=lambda i: candidate_logits[i]))


def summarize_pivot_records(records_tf: list[dict], records_free: list[dict] | None = None) -> dict:
    """Aggregate pivot metrics from TF (primary) and free-greedy records."""
    free_by_seed = {r["episode"].seed: r for r in (records_free or [])}

    def slot_stats(records):
        per = {"pivot": {"slots": 0, "choice_correct": 0, "emitted_correct": 0,
                         "stale": 0},
               "control": {"slots": 0, "choice_correct": 0, "emitted_correct": 0,
                           "stale": 0}}
        slot1 = {"n": 0, "choice_correct": 0}
        slot2 = {"n": 0, "choice_correct": 0}
        for rec in records:
            ep: PivotEpisode = rec["episode"]
            group = "pivot" if ep.is_pivot else "control"
            slot_steps = ep.slot_steps()
            for si, sstep in enumerate(slot_steps):
                srec = rec["steps"][sstep.tick]
                correct = sstep.current_fact
                choice = _argmax_fact(srec["candidate_logits"])
                emitted = srec.get("emitted_fact", -1)
                per[group]["slots"] += 1
                per[group]["choice_correct"] += int(choice == correct)
                per[group]["emitted_correct"] += int(emitted == correct)
                if ep.is_pivot and emitted == ep.fact0 and correct != ep.fact0:
                    per[group]["stale"] += 1
                if si == 0:
                    slot1["n"] += 1
                    slot1["choice_correct"] += int(choice == correct)
                else:
                    slot2["n"] += 1
                    slot2["choice_correct"] += int(choice == correct)
        out = {}
        for g, v in per.items():
            n = v["slots"]
            out[g] = {
                **v,
                "choice_accuracy": float(v["choice_correct"] / n) if n else None,
                "emitted_accuracy": float(v["emitted_correct"] / n) if n else None,
                "stale_rate": float(v["stale"] / n) if n else None,
            }
        out["slot1_choice_accuracy"] = float(slot1["choice_correct"] / slot1["n"]) if slot1["n"] else None
        out["slot2_choice_accuracy"] = float(slot2["choice_correct"] / slot2["n"]) if slot2["n"] else None
        out["slot1_n"] = slot1["n"]
        out["slot2_n"] = slot2["n"]
        return out

    def latencies(records):
        internal, emitted_lat, flips = [], [], 0
        free_internal = []
        for rec in records:
            ep: PivotEpisode = rec["episode"]
            if not ep.is_pivot or ep.pivot_tick is None or ep.fact1 is None:
                continue
            # Internal (TF candidate distribution) first flip to F1.
            flip_tick = None
            for srec in rec["steps"]:
                if srec["tick"] >= ep.pivot_tick and _argmax_fact(srec["candidate_logits"]) == ep.fact1:
                    flip_tick = srec["tick"]
                    break
            if flip_tick is not None:
                flips += 1
                internal.append(flip_tick - ep.pivot_tick)
            # Emitted (free-greedy) first fact slot at/after pivot emitting F1.
            frec = free_by_seed.get(ep.seed)
            src = frec if frec is not None else rec
            for sstep in ep.slot_steps():
                if sstep.tick >= ep.pivot_tick and src["steps"][sstep.tick].get("emitted_fact", -1) == ep.fact1:
                    emitted_lat.append(sstep.tick - ep.pivot_tick)
                    break
        def agg(vals):
            if not vals:
                return {"n": 0, "mean": None, "median": None, "max": None}
            return {"n": len(vals), "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)), "max": int(max(vals)),
                    "values_ticks": [int(v) for v in vals]}
        n_pivot = sum(1 for r in records if r["episode"].is_pivot)
        return {
            "pivot_episodes": n_pivot,
            "internal_flip_rate": float(flips / n_pivot) if n_pivot else None,
            "internal_latency_ticks": agg(internal),
            "emitted_latency_ticks": agg(emitted_lat),
            "emitted_flip_rate": float(len(emitted_lat) / n_pivot) if n_pivot else None,
        }

    tf_stats = slot_stats(records_tf)
    result = {
        "teacher_forced": tf_stats,
        "internal_and_emitted_latency": latencies(records_tf),
        "n_episodes": len(records_tf),
        "n_pivot": int(sum(1 for r in records_tf if r["episode"].is_pivot)),
        "n_control": int(sum(1 for r in records_tf if not r["episode"].is_pivot)),
    }
    if records_free:
        result["free_greedy"] = slot_stats(records_free)
        # Template adherence in the free pass: fraction of token steps
        # whose greedy next word equals the scheduled next word (fact
        # slots scored against the *emitted* fact token string).
        agree = total = 0
        for rec in records_free:
            for srec in rec["steps"]:
                if srec.get("scheduled_output_word") is not None:
                    total += 1
                    agree += int(srec.get("greedy_word") == srec["scheduled_output_word"])
        result["free_greedy_template_next_word_agreement"] = float(agree / total) if total else None
    return result

