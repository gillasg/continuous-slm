"""Phase 6 training augmentation: recipe slice + long-silence fixes.

Phase 4 weaknesses addressed here (see reports/phase4-openended-fullduplex.md):

* recipe fact-update slice scored 3/7.  The model tended to re-assert the
  old ingredient in a correction frame instead of naming the replacement.
* silence did not extrapolate: 0 false alarms inside the trained 24-44 tick
  idle range, but about 1,050 non-idle emissions across each 1,050 tick
  long-horizon idle stretch.

Augmentation (training split only; test split untouched):

* forced-domain ``recipe`` fact-update episodes from the train seed range
  (``RECIPE_SEED_START``), oversampling the weak domain;
* custom substitution episodes (``CUSTOM_RECIPES``) with dish/ingredient
  pairs that occur in no Phase 4 split pool, and phrasings written for
  Phase 6.  The disjointness test in ``tests/test_phase6.py`` asserts the
  custom entities/strings do not collide with the Phase 4 test pool;
* silent-monitor episodes with idle totals of 260-700 ticks and a small
  number of long-horizon training episodes with 600 idle ticks, so the
  recurrent state sees long stretches of repeated `` idle`` tokens in
  training instead of only in evaluation.
"""

from __future__ import annotations

import random

from .openended import (PHRASINGS, RECIPES, generate_openended_episode,
                        _entity_strings_for_split)

RECIPE_SEED_START = 710_000
CUSTOM_RECIPE_SEED_START = 720_000
LONG_MONITOR_SEED_START = 730_000
LONG_HORIZON_TRAIN_SEED_START = 740_000

# (dish, old ingredient, new ingredient): none of these strings appear in
# any Phase 4 split pool (asserted in tests).
CUSTOM_RECIPES = [
    ("harissa chickpea stew", "harissa", "berbere"),
    ("gochujang tofu bowl", "gochujang", "doenjang"),
    ("baharat lamb tagine", "ras el hanout", "baharat"),
    ("sumac chicken plate", "preserved lemon", "sumac"),
    ("black garlic ramen", "black garlic", "shoyu"),
    ("green shakshuka", "za'atar", "dukkah"),
    ("smoked beetroot tartare", "liquid smoke", "chipotle adobo"),
    ("pearl barley risotto", "pearl barley", "farro"),
]

_CUSTOM_REQ = [
    "Tonight I am cooking {dish}; walk me through the seasoning step by step.",
    "I need seasoning guidance for {dish} while I prep everything.",
    "Tell me how to season {dish} - I am mid-prep right now.",
]
_CUSTOM_A = [
    "Begin with {dish}: add {old} to the base first so the flavour builds slowly, and keep stirring gently while",
    "Season {dish} with {old} from the outset so it blooms in the heat while",
    "For {dish}, the {old} goes in at the very start to infuse the whole pot, and you keep stirring softly while",
]
_CUSTOM_EVENT = [
    "Kitchen note: there is no {old} left for the {dish} - use {new} instead.",
    "Substitution alert: leave the {old} out of the {dish}; {new} goes in instead.",
    "We just ran out of {old} for the {dish} - {new} takes its place.",
]
_CUSTOM_B = [
    " the {dish} will get {new} now instead, stirred in at the same stage, so the flavour stays deep without the {old}.",
    " - swap it over: {new} goes in place of the {old} from the start, and the dish will still taste warm and rounded.",
    " so season the {dish} with {new} instead, right from the start, and leave the {old} out entirely.",
]

CUSTOM_TEMPLATES = _CUSTOM_REQ + _CUSTOM_A + _CUSTOM_EVENT + _CUSTOM_B


def _fmt(template, **kw):
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def custom_recipes_disjoint_from_test() -> bool:
    """True when no custom string collides with any Phase 4 test entity."""
    test_entities = _entity_strings_for_split("test")
    custom = {s for row in CUSTOM_RECIPES for s in row}
    return not (custom & test_entities)


def custom_templates_disjoint_from_phase4() -> bool:
    existing = {t for split in PHRASINGS.values() for opts in split.values()
                for t in opts}
    return not (set(CUSTOM_TEMPLATES) & existing)


def make_recipe_oversample(n: int, seed_start: int = RECIPE_SEED_START) -> list:
    """Forced-domain recipe fact episodes, train split, fresh seed range."""
    return [generate_openended_episode(seed_start + i, "train", "fact_update",
                                       subtype="recipe") for i in range(n)]


def make_custom_recipe_episodes(n: int,
                                seed_start: int = CUSTOM_RECIPE_SEED_START) -> list:
    """Substitution episodes over CUSTOM_RECIPES with Phase 6 phrasings."""
    from .openended import OEEpisode, Segment

    if not custom_recipes_disjoint_from_test():
        raise AssertionError("custom recipe entities collide with test pool")
    if not custom_templates_disjoint_from_phase4():
        raise AssertionError("custom recipe phrasings collide with Phase 4")
    out = []
    for i in range(n):
        seed = seed_start + i
        rng = random.Random(seed * 1_000_003 + 97)
        dish, old_i, new_i = CUSTOM_RECIPES[rng.randrange(len(CUSTOM_RECIPES))]
        req = _fmt(_CUSTOM_REQ[rng.randrange(len(_CUSTOM_REQ))], dish=dish)
        gen_a = _fmt(_CUSTOM_A[rng.randrange(len(_CUSTOM_A))],
                     dish=dish, old=old_i)
        event = _fmt(_CUSTOM_EVENT[rng.randrange(len(_CUSTOM_EVENT))],
                     dish=dish, old=old_i, new=new_i)
        gen_b = _fmt(_CUSTOM_B[rng.randrange(len(_CUSTOM_B))],
                     dish=dish, old=old_i, new=new_i)
        segments = [Segment("event", req, "initial_request"),
                    Segment("gen", gen_a, "gen_a"),
                    Segment("event", event, "fact_update"),
                    Segment("gen", gen_b, "gen_b")]
        meta = {"domain": "recipe", "old_fact": old_i, "new_fact": new_i,
                "entity": dish, "entities": [dish, old_i, new_i],
                "relevant_mid": True, "goal_shift": False,
                "mid_role": "fact_update"}
        out.append(OEEpisode(seed=seed, split="train",
                             category="fact_update", subtype="recipe",
                             segments=segments, meta=meta))
    return out


def make_long_monitor_episodes(n: int,
                               seed_start: int = LONG_MONITOR_SEED_START) -> list:
    """Silent-monitor training episodes with 260-700 idle ticks."""
    out = []
    for i in range(n):
        subtype = "anomaly" if i % 2 == 0 else "idle_only"
        idle_total = 260 + (i * 53) % 440
        out.append(generate_openended_episode(
            seed_start + i, "train", "silent_monitor", subtype=subtype,
            idle_total=idle_total))
    return out


def make_long_horizon_train_episodes(n: int,
                                     seed_start: int = LONG_HORIZON_TRAIN_SEED_START) -> list:
    """Long-horizon training episodes with 600 idle ticks."""
    return [generate_openended_episode(seed_start + i, "train", "long_horizon",
                                       idle_total=600) for i in range(n)]


def augmentation_episodes(recipe_oversample: int = 96,
                          custom_recipe: int = 64,
                          long_monitor: int = 24,
                          long_horizon_train: int = 6) -> list:
    """All Phase 6 augmentation episodes (train split only)."""
    eps = []
    eps += make_recipe_oversample(recipe_oversample)
    eps += make_custom_recipe_episodes(custom_recipe)
    eps += make_long_monitor_episodes(long_monitor)
    eps += make_long_horizon_train_episodes(long_horizon_train)
    return eps


def augmentation_counts() -> dict:
    return {
        "recipe_oversample": len(make_recipe_oversample(96)),
        "custom_recipe": len(make_custom_recipe_episodes(64)),
        "long_monitor": len(make_long_monitor_episodes(24)),
        "long_horizon_train": len(make_long_horizon_train_episodes(6)),
        "custom_recipes_disjoint_from_test": custom_recipes_disjoint_from_test(),
        "custom_templates_disjoint_from_phase4": custom_templates_disjoint_from_phase4(),
        "long_monitor_idle_range": [260, 699],
        "seed_starts": {"recipe": RECIPE_SEED_START,
                        "custom_recipe": CUSTOM_RECIPE_SEED_START,
                        "long_monitor": LONG_MONITOR_SEED_START,
                        "long_horizon_train": LONG_HORIZON_TRAIN_SEED_START},
    }
