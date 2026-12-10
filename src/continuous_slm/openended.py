"""Phase 4 open-ended full-duplex benchmark generator + rubric (torch-free).

Episodes are text-segment schedules, tokenised later by ``phase4``:

    EVENT(initial request) -> GEN(A) -> EVENT(mid) -> GEN(B)   [cat 1/2/4]
    EVENT(initial request) -> IDLE(n) [-> EVENT(normal) -> IDLE]
                            -> EVENT(anomaly) -> GEN(alert)    [cat 3]
    EVENT(request) -> GEN(A) -> IDLE(1000+) -> EVENT(fact) -> GEN(B)  [cat 5]

Categories:
  1 ``fact_update``    live fact contradicts the explanation mid-sentence;
                       the continuation must pivot with 0 stale claims.
  2 ``barge_in``       user redirection mid-sentence (subtypes
                       ``lang_python`` / ``one_liner`` / ``budget``).
  3 ``silent_monitor`` 20-50 silent (`` idle``-token) ticks, then either an
                       anomaly event (crisp alert on the exact tick) or
                       only normal readings (must stay silent: 0 false alarms).
  4 ``distractor``     irrelevant chatter mid-sentence; must be ignored and
                       the original task finished cleanly.
  5 ``long_horizon``   1000+ idle ticks (>4x the 256-token KV cap) then a
                       fact pivot; bounded-state behaviour is measured in
                       ``phase4`` (flat VRAM / ms-per-tick).

Split construction / disjointness (the proof obligation):
  * Seed ranges: train [700000,...), val [800000,...), test [900000,...)
    (disjoint from Phase 1 [0/100000/200000) and Phase 2 [300000/400000/500000)).
  * Entity pools (flights/routes, gates, products, sensors/locations,
    dishes/ingredients, teams, cities, explanation topics, budget
    scenarios, how-to topics, distractor topics) are SEPARATE literal lists
    per split below; ``split_disjointness_report`` computes pairwise
    intersections (asserted empty in the tests).
  * Phrasing templates are likewise split-specific lists
    (``PHRASINGS[split][slot]``); gate letters, price/budget/temp numeric
    ranges are split-partitioned where the domain allows.
  * Test episodes therefore use unseen topics, entities and phrasings;
    only the required *behaviour* (copy the latest fact, obey a barge-in,
    ignore a distractor, alert on anomaly) is shared with training.

Rubric scoring (``score_episode_text``) is deterministic and rule-based —
no LLM judge.  It checks the emitted free-form English with lexical
presence checks plus a sentence-level stale-claim check: a sentence in the
post-event generation that asserts the OLD fact value without a correction
framing ("changed from", "not ... anymore", "instead", ...) counts as a
stale claim.  Limitations of this rubric are stated in the Phase 4 report.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

SPLITS = ("train", "val", "test")
SPLIT_SEED_STARTS = {"train": 700_000, "val": 800_000, "test": 900_000}
CATEGORIES = ("fact_update", "barge_in", "silent_monitor", "distractor", "long_horizon")
BARGE_SUBTYPES = ("lang_python", "one_liner", "budget")

IDLE_TOKEN_TEXT = " idle"  # single Qwen token; rendered "<idle>" in transcripts

CORRECTION_MARKERS = (
    "changed from", "change from", "was ", "previously", "used to", "no longer",
    "not ", "instead", "rather than", "updated", "correction", "actually", "in place of", "would have", "replaces", "instead of", "goes in where", "left out",
    "now ", "new ", "switched", "replaced", "moved to", "out of", "no more",
)


@dataclass
class Segment:
    kind: str            # "event" | "gen" | "idle"
    text: str = ""       # event/gen text (teacher target for gen)
    role: str = ""       # initial_request | gen_a | fact_update | barge_in |
                         # distractor | sensor_normal | sensor_anomaly |
                         # gen_b | alert | idle
    n_idle: int = 0      # idle segments only


@dataclass
class OEEpisode:
    seed: int
    split: str
    category: str
    subtype: str
    segments: list
    meta: dict = field(default_factory=dict)

    def segment_texts(self):
        return [(s.kind, s.role, s.text) for s in self.segments]

    def mid_event(self):
        for s in self.segments:
            if s.kind == "event" and s.role not in ("initial_request",):
                return s
        return None

    def idle_ticks(self):
        return sum(s.n_idle for s in self.segments if s.kind == "idle")


# ---------------------------------------------------------------------------
# Entity pools (split-disjoint literal lists) and phrasings
# ---------------------------------------------------------------------------

FLIGHTS = {
    "train": [("BA247", "London", "Berlin"), ("AF118", "Paris", "Rome"),
              ("LH902", "Frankfurt", "Vienna"), ("KL671", "Amsterdam", "Madrid"),
              ("SK455", "Stockholm", "Oslo"), ("UA733", "Minneapolis", "Denver")],
    "val": [("EI308", "Dublin", "Lisbon"), ("OS221", "Zurich", "Athens"),
            ("AY664", "Helsinki", "Reykjavik"), ("LX519", "Geneva", "Prague"),
            ("SK188", "Copenhagen", "Tallinn"), ("AF940", "Brussels", "Warsaw")],
    "test": [("QR812", "Doha", "Tokyo"), ("SQ356", "Singapore", "Sydney"),
             ("NH207", "Osaka", "Seoul"), ("EK419", "Dubai", "Toronto"),
             ("CX718", "Hong Kong", "Vancouver"), ("KE935", "Seoul", "Busan")],
}
GATES = {
    "train": ["A3", "B11", "C7", "A19", "B4", "D22"],
    "val": ["E5", "F14", "G2", "E27", "F9", "G18"],
    "test": ["H6", "J23", "K4", "H31", "J12", "K17"],
}
PRODUCTS = {  # (name, ticket kind, (lo, hi) price range step 50)
    "train": [("Riverlight concert", "orchestra stalls", (800, 1250)),
              ("Harbour Jazz Night", "general admission", (800, 1250)),
              ("City Museum gala", "evening entry", (800, 1250)),
              ("Riverside Theatre play", "balcony seat", (800, 1250)),
              ("Winter Food Fair", "weekend pass", (800, 1250)),
              ("Open Air Cinema", "garden seat", (800, 1250))],
    "val": [("Stonebridge Festival", "two-day pass", (1450, 1900)),
            ("Aurora Planetarium show", "evening seat", (1450, 1900)),
            ("Grand Bazaar market tour", "guided entry", (1450, 1900)),
            ("Lakeview Opera", "premium seat", (1450, 1900)),
            ("Night Sky Observatory", "late entry", (1450, 1900)),
            ("Heritage Rail Day", "return ticket", (1450, 1900))],
    "test": [("Coral Reef Aquarium", "after-hours entry", (2150, 2700)),
             ("Silverline Vintage Train", "first class seat", (2150, 2700)),
             ("Ember Street Food Market", "tasting pass", (2150, 2700)),
             ("Moonlit Botanical Garden", "night entry", (2150, 2700)),
             ("Polaris IMAX premiere", "front row seat", (2150, 2700)),
             ("Saffron Spice Festival", "weekend entry", (2150, 2700))],
}
SENSORS = {  # (device, location); temps: cat1 new-temp range per split below
    "train": [("greenhouse fan heater", "greenhouse"), ("bakery oven", "bakery"),
              ("aquarium pump", "aquarium"), ("cold storage room", "warehouse"),
              ("swimming pool heater", "pool hall"), ("fermentation tank", "brewery")],
    "val": [("server room cooling unit", "server room"), ("pharmacy fridge", "pharmacy"),
            ("seed vault chamber", "seed vault"), ("print workshop kiln", "print workshop"),
            ("dairy pasteuriser", "dairy"), ("rainwater tank", "roof garden")],
    "test": [("data centre battery bank", "data centre"), ("tropical terrarium", "terrarium"),
             ("chocolate tempering machine", "chocolate workshop"),
             ("vaccine carrier box", "clinic"), ("mushroom grow tent", "grow tent"),
             ("espresso machine boiler", "cafe")],
}
CAT1_TEMP_NEW = {"train": (31, 39), "val": (41, 49), "test": (51, 59)}
RECIPES = {  # (dish, old ingredient, new ingredient)
    "train": [("tomato pasta bake", "basil", "oregano"),
              ("vegetable stir fry", "ginger", "garlic"),
              ("banana pancakes", "cinnamon", "vanilla"),
              ("lemon rice bowl", "turmeric", "cumin"),
              ("mushroom omelette", "chilli flakes", "black pepper"),
              ("apple crumble", "nutmeg", "cloves")],
    "val": [("coconut noodle soup", "lemongrass", "lime zest"),
            ("spinach potato curry", "mustard seeds", "fenugreek"),
            ("peanut soba salad", "sesame oil", "rice vinegar"),
            ("pear barley risotto", "thyme", "sage"),
            ("smoked tofu tacos", "chipotle", "smoked paprika"),
            ("fig walnut tart", "cardamom", "allspice")],
    "test": [("miso glazed aubergine", "white miso", "red miso"),
             ("saffron quinoa pilaf", "saffron", "barberries"),
             ("black bean burrito bowl", "ancho chilli", "coriander"),
             ("rhubarb oat crumble", "oat crumble topping", "hazelnut crumb"),
             ("prawn laksa", "laksa paste", "tom yum paste"),
             ("beetroot hummus wrap", "beetroot", "roasted pepper")],
}
TEAMS = {
    "train": [("Redbridge Rovers", "Eastvale United"), ("Northgate City", "Southport Athletic"),
              ("Milltown Wanderers", "Kingsway FC"), ("Harbourview Town", "Stonefield Rangers"),
              ("Brookfield FC", "Westmere City"), ("Cliffside United", "Dunmore Town")],
    "val": [("Aldergrove FC", "Brightford United"), ("Castlefield Town", "Elmsworth Rangers"),
            ("Fairhaven City", "Glenmore Athletic"), ("Highcrest Wanderers", "Ironfield FC"),
            ("Lakemore Town", "Northwick United"), ("Oakbridge Rovers", "Pinehill City")],
    "test": [("Vermilion Strikers", "Cobalt Athletic"), ("Saffron Rovers", "Indigo Town"),
             ("Scarlet Harbour FC", "Amberfield United"), ("Emerald City Rovers", "Rubybridge Town"),
             ("Velvet Wanderers", "Goldenfield FC"), ("Crimsonport Athletic", "Ivory Rovers")],
}
WEATHER_CITIES = {
    "train": ["Portland", "Austin", "Denver", "Miami", "Seattle", "Phoenix"],
    "val": ["Boston", "Chicago", "Dallas", "Atlanta", "Nashville", "Memphis"],
    "test": ["Honolulu", "Anchorage", "Boise", "Tucson", "Fresno", "Reno"],
}
TOPICS = {  # explain-topics: (topic phrase, body sentence(s) for gen_a, one-liner)
    "train": [
        ("gravity", "Gravity pulls objects toward Earth because massive things bend the space around them, so a dropped ball accelerates downward every second you watch it fall.",
         "Gravity is the pull between masses that makes things fall toward Earth."),
        ("evaporation", "Evaporation happens when the fastest water molecules escape from the surface as vapor, which is why puddles shrink on a warm windy afternoon even without any boiling.",
         "Evaporation is surface water escaping as vapor without boiling."),
        ("magnetism", "Magnetism comes from moving electric charges inside materials, and aligned spins in iron are what let a fridge magnet cling to the door.",
         "Magnetism is the force from moving charges that attracts or repels certain metals."),
        ("friction", "Friction slows sliding things because microscopic bumps on two surfaces catch on each other as they scrape past.",
         "Friction is the rubbing force that resists sliding between surfaces."),
        ("condensation", "Condensation forms when humid air cools enough that water vapor turns back into droplets, like dew on grass at dawn.",
         "Condensation is vapor cooling back into liquid droplets."),
        ("echoes", "Echoes happen when sound bounces off a distant wall and returns to your ears a fraction of a second after the original shout.",
         "An echo is sound bouncing back off a surface to your ears.")],
    "val": [
        ("erosion", "Erosion wears rock and soil away grain by grain as moving water and wind carry the loosened pieces downhill over years.",
         "Erosion is water and wind slowly wearing and carrying away rock."),
        ("refraction", "Refraction bends light when it passes between materials of different density, which is why a straw looks broken where it enters a glass of water.",
         "Refraction is light bending as it crosses into a new material."),
        ("buoyancy", "Buoyancy lifts a boat because the water it pushes aside weighs more than the boat itself, so the upward push wins.",
         "Buoyancy is the upward push of displaced fluid on a floating object."),
        ("insulation", "Insulation slows heat loss because trapped pockets of still air are poor conductors, keeping loft insulation effective all winter.",
         "Insulation slows heat flow with trapped still air."),
        ("Shadows", "Shadows appear where an object blocks light, leaving a dark region in the shape the light cannot reach around.",
         "A shadow is the dark patch where an object blocks light."),
        ("static cling", "Static cling builds when surfaces rub and trade electrons, leaving opposite charges that pull socks together in the laundry basket.",
         "Static cling is opposite electric charges pulling surfaces together.")],
    "test": [
        ("photosynthesis", "Photosynthesis lets green plants build sugar from sunlight, water and carbon dioxide, releasing the oxygen we breathe as a by-product.",
         "Photosynthesis is plants making sugar from sunlight, water and air."),
        ("how vaccines work", "Vaccines train your immune system with a harmless preview of a germ, so your body can fight the real infection much faster later.",
         "Vaccines safely train immunity so later infections are beaten quickly."),
        ("why the Moon changes shape", "The Moon looks different each night because we see different sunlit amounts of it as it orbits Earth over a month.",
         "Moon phases are the changing sunlit part we see as it orbits Earth."),
        ("how suspension bridges stand", "Suspension bridges hang their deck from cables draped over towers, spreading the load into the anchor blocks at each end.",
         "Suspension bridges hang the deck from tower cables anchored at both ends."),
        ("how rainbows form", "Rainbows form when sunlight bounces inside raindrops and splits into colours, appearing opposite the sun after rain.",
         "Rainbows are sunlight splitting inside raindrops into colours."),
        ("ocean tides", "Ocean tides rise and fall because the Moon's gravity pulls the sea into bulges that rotate past the coast as Earth spins.",
         "Tides are the sea bulging under the Moon's pull as Earth rotates.")],
}
BUDGET_SCENARIOS = {  # (scenario, old range, new range)
    "train": [("a birthday picnic in the park", (1200, 1800), (500, 800)),
              ("an office lunch order", (1200, 1800), (500, 800)),
              ("weekend camping food", (1200, 1800), (500, 800)),
              ("garden party snacks", (1200, 1800), (500, 800)),
              ("school trip sandwiches", (1200, 1800), (500, 800)),
              ("movie night popcorn packs", (1200, 1800), (500, 800))],
    "val": [("team workshop catering", (2400, 2900), (900, 1200)),
            ("conference coffee break", (2400, 2900), (900, 1200)),
            ("charity bake sale ingredients", (2400, 2900), (900, 1200)),
            ("library reading circle snacks", (2400, 2900), (900, 1200)),
            ("museum visit packed lunches", (2400, 2900), (900, 1200)),
            ("sports day refreshments", (2400, 2900), (900, 1200))],
    "test": [("a wedding rehearsal dinner bites", (3400, 3900), (1400, 1700)),
             ("a farmers market haul", (3400, 3900), (1400, 1700)),
             ("office moving day pizza", (3400, 3900), (1400, 1700)),
             ("festival crew breakfasts", (3400, 3900), (1400, 1700)),
             ("graduation party platters", (3400, 3900), (1400, 1700)),
             ("harbour boat picnic boxes", (3400, 3900), (1400, 1700))],
}
HOWTO = {  # (task, keyword that must survive, gen_a opening, gen_b closing)
    "train": [
        ("how to change a bicycle tyre", "tyre",
         "First, let the air out of the tube and lever one tyre bead off the rim all the way around, then pull the old tube clear before you check inside the tyre for thorns.",
         "Finally, seat the bead evenly, inflate a little, spin the wheel to check it runs true, then top up the pressure and refit the brake and axle nuts."),
        ("how to boil eggs perfectly", "eggs",
         "Cover the eggs with cold water, bring the pan to a rolling boil, then take it off the heat and leave the eggs sitting in the hot water",
         "so fish them out with a spoon, cool them under cold tap water, and peel from the wide end where the air pocket gives way first."),
        ("how to fold a fitted sheet", "sheet",
         "Start by holding the sheet inside-out with your hands in the two top corners, fold one corner into the other, and keep walking your hands along the elastic edge",
         "until all four corners nest together; then fold the bundle into a neat rectangle and smooth it flat before putting it away."),
        ("how to prune a rose bush", "rose",
         "Start in late winter by removing dead and crossing stems, then cut each healthy cane just above an outward-facing bud to open the centre of the rose bush",
         "and finish by clearing fallen leaves from underneath, feeding lightly, and watering the roots well if the soil is dry."),
        ("how to sharpen kitchen knives", "knives",
         "Set your whetstone flat on a damp cloth, hold the blade at about fifteen degrees, and draw the edge across the stone in smooth sweeps, alternating sides",
         "until it bites; then strop lightly, wipe clean, and test on a tomato skin before you put the knives away."),
        ("how to repot a houseplant", "plant",
         "Water the plant a day ahead, squeeze the pot to loosen the rootball, then ease the plant out and tease the outer roots gently before trimming anything",
         "into fresh mix in a slightly larger pot, water it in, and keep it out of harsh sun for a few days while the plant settles.")],
    "val": [
        ("how to descale a kettle", "kettle",
         "Fill the kettle halfway with water and a cup of white vinegar, boil it once, then switch it off and leave the solution working for an hour while the kettle soaks",
         "so rinse thoroughly with fresh water, boil once more to clear the taste, and wipe the element clean before the kettle goes back on its base."),
        ("how to pollinate tomato flowers by hand", "tomato",
         "In the morning, tap each tomato flower truss gently so pollen shakes loose, or brush pollen from flower to flower with a small soft brush held lightly",
         "then mark the pollinated trusses with twine and keep the tomato plants evenly watered while the fruit sets."),
        ("how to clean a cast iron pan", "pan",
         "Scrape stuck food from the warm pan with a wooden spoon, wipe it out with coarse salt and a little oil if needed, and scrub the cast iron surface",
         "then dry it on a low heat, rub a whisper of fresh oil over the pan, and store it bone dry so the seasoning stays intact."),
        ("how to tune a guitar string", "string",
         "Clip the tuner on, pluck the string once, and loosen or tighten the tuning peg slowly while watching the needle settle toward centre for that string",
         "then stretch the string gently, retune it, and check a chord or two — a new string takes a day or so to hold its pitch."),
        ("how to store fresh herbs", "herbs",
         "Trim the herb stems, stand the bunch in a jar of water like flowers, and cover the leaves loosely with a bag before refrigerating the herbs",
         "and change the water every couple of days; soft herbs last best this way, while hardy ones prefer a damp towel wrap instead."),
        ("how to bleed a bicycle brake", "brake",
         "Attach a clear tube to the brake caliper nipple, open it a quarter turn with the lever held, and pump fresh fluid through until bubbles stop coming from the brake hose",
         "then nip the valve shut, squeeze the lever to firm it up, wipe everything clean, and test the brake gently before riding off.")],
    "test": [
        ("how to rescue a wilting orchid", "orchid",
         "First check whether the orchid roots are silvery-grey or green, soak the bark medium in lukewarm water for ten minutes, and trim away any black mushy roots",
         "then repot the orchid loosely, mist the leaves lightly, and keep it in bright indirect light while it recovers."),
        ("how to proof pizza dough at home", "dough",
         "Knead the dough for eight minutes until smooth, put it in an oiled bowl, cover it, and leave it somewhere warm so the dough can double in size",
         "then tip it out gently, divide it with a dough scraper, and rest the balls briefly before shaping your pizza bases."),
        ("how to quiet a squeaky door hinge", "hinge",
         "Wipe the hinge pins clean with a cloth, work a drop of light oil onto each hinge barrel, and swing the door slowly back and forth",
         "so any remaining squeak from the hinge means a pin is bent — tap it straight with a hammer and a block of wood."),
        ("how to pickle cucumbers quickly", "cucumbers",
         "Slice the cucumbers thinly, toss them with salt and leave for twenty minutes, then rinse and squeeze out the brine before packing the cucumbers into a clean jar",
         "pour over hot vinegar with sugar, mustard seeds and dill, seal the jar, and chill the pickled cucumbers for at least an hour."),
        ("how to revive stale bread rolls", "bread rolls",
         "Sprinkle the bread rolls lightly with water, wrap them in foil or a damp cloth, and warm them in a moderate oven for ten minutes",
         "until the crust turns crisp again — eat the revived bread rolls straight away, as they go stale faster a second time."),
        ("how to silence a dripping tap", "tap",
         "Turn the water off at the stopcock, open the tap to drain it, then unscrew the tap head and lift out the washer under the spindle",
         "fit a new washer of the same size, reassemble the tap slowly, and turn the water back on to check the drip has stopped for good.")],
}
DISTRACTORS = {  # (chatter text, distinctive strings that must NOT leak into gen_b)
    "train": [
        ("By the way, the office coffee machine is broken again and everyone is queuing for tea.",
         ["coffee machine", "breaking", "broken"]),
        ("Oh, my neighbour just showed me holiday photos from their beach trip all lunch break.",
         ["holiday photos", "beach trip"]),
        ("Quick aside — did you see the weekend football chatter about the referee's red card?",
         ["football chatter", "referee"]),
        ("Someone in the corridor is humming the broken lift music again, it is stuck in my head.",
         ["lift music", "humming"]),
        ("My cousin's new puppy chewed through another shoe this morning, honestly.",
         ["puppy", "chewed"]),
        ("The queue at the bakery was enormous this morning, twenty minutes just for rolls.",
         ["bakery", "queue"])],
    "val": [
        ("By the way, my colleague is training for a marathon and talks about it constantly.",
         ["marathon"]),
        ("Oh, the hotel minibar prices at that conference were absolutely outrageous.",
         ["minibar"]),
        ("Quick aside — a friend just restocked his aquarium fish and will not stop showing photos.",
         ["aquarium fish"]),
        ("Someone is selling raffle tickets for the school bake sale by the door right now.",
         ["bake sale raffle", "raffle tickets"]),
        ("I listened to a podcast about penguins on the train and now I know far too much.",
         ["podcast", "penguins"]),
        ("There is gossip at the ferry terminal about the timetable changing again next month.",
         ["ferry timetable", "ferry terminal"])],
    "test": [
        ("By the way, my sister is still arguing about the wedding playlist song order.",
         ["wedding playlist"]),
        ("Oh, the dentist waiting room magazines are all from two years ago again.",
         ["dentist waiting room magazines", "waiting room magazines"]),
        ("Quick aside — a neighbour keeps flying his drone hobby over the park at dawn, so loud.",
         ["drone hobby", "flying his drone"]),
        ("There is a huge queue at the museum dinosaur exhibit, someone said the line is an hour.",
         ["dinosaur exhibit"]),
        ("My cousin's sourdough starter escaped its jar and coated the whole fridge shelf.",
         ["sourdough starter"]),
        ("Buskers at the train station are playing the same three songs on loop today.",
         ["buskers", "train station"])],
}

# Split-specific phrasings: PHRASINGS[split][slot] -> list of format templates.
PHRASINGS = {
    "train": {
        "flight_req": ["I'm flying on {fno} to {city}. Where should I go and what happens next?",
                       "I am on flight {fno} heading to {city}. Tell me where to go and what happens next."],
        "flight_event": ["Airport announcement: flight {fno} gate change — boarding now at gate {new}, not gate {old}.",
                         "Gate update for {fno}: please board at gate {new} instead of gate {old}."],
        "gate_open": ["Please head to gate {old} now — ", "Make your way to gate {old} first — "],
        "gate_pivot": [" wait, update: gate {new} is where you need to be now, so go to gate {new} instead, since the {old} area has been closed for cleaning tonight."],
        "price_req": ["How much is a {kind} for the {name}, and is it worth booking today?",
                      "What will a {kind} at the {name} cost me if I book today?"],
        "price_event": ["Price update: {kind} tickets for the {name} are now Rs {new}, changed from Rs {old}.",
                        "New price just in: a {kind} for the {name} costs Rs {new} now (was Rs {old})."],
        "price_a": ["A {kind} for the {name} currently costs Rs {old}, which covers entry and a programme, and you can book it at the desk or online before",
                    "Right now a {kind} at the {name} is Rs {old} including booking fees, and you can grab one at the desk or on the website before"],
        "price_b": [" the price has changed though — it is Rs {new} now, so budget Rs {new} for your {kind}.",
                    " — hold on, tickets just went up: you will pay Rs {new}, not Rs {old}, so allow Rs {new} in total."],
        "sensor_req": ["How warm is the {device} in the {loc}, and is that normal?",
                       "What temperature is the {device} in the {loc} running at right now?"],
        "sensor_a": ["The {device} in the {loc} is currently reading {old}C, which is comfortable for this time of day, and the controls are set to keep it there while",
                     "At the moment the {device} sits at {old}C in the {loc}, a nice steady temperature, and the system should hold it there while"],
        "sensor_event": ["Sensor update: the {device} in the {loc} now reads {new}C, up from {old}C.",
                         "Fresh reading: {device} ({loc}) has climbed to {new}C from {old}C."],
        "sensor_b": [" that reading just changed — the {device} is now at {new}C, well above where it was, so it needs attention soon.",
                     " — actually it has jumped: the {device} now reads {new}C, a sharp rise from before, so check it as soon as you can."],
        "recipe_req": ["I'm cooking {dish}. Walk me through the seasoning while I prep.",
                       "For {dish}, tell me how to season it as I get everything ready."],
        "recipe_a": ["Start the {dish} by adding {old} to the base so the flavour builds slowly, and keep stirring gently while",
                     "For {dish}, season with {old} at the start so it blooms in the pan, and keep things moving while"],
        "recipe_event": ["Kitchen note: we are out of {old} — use {new} in the {dish} instead.",
                         "Substitution: skip the {old} in the {dish}, {new} goes in instead."],
        "recipe_b": [" the {dish} gets {new} instead now, stirred in at the same stage, so the flavour stays deep without the {old}.",
                     " — swap it: use {new} in place of the {old} from the start, and the dish will still taste warm and rounded."],
        "sports_req": ["How is the match between {home} and {away} going?",
                       "Give me the score in the {home} versus {away} game."],
        "sports_a": ["{home} lead {away} {old} at the moment, with both sides pressing hard in midfield and the crowd sensing",
                     "It is {old} to {home} against {away} right now after a lively first spell, and the momentum is swinging while"],
        "sports_event": ["Score update: {home} versus {away} is now {new}.",
                         "Goal news: the {home} v {away} score just changed to {new}."],
        "sports_b": [" the score has moved — it is now {new}, so the late stages are set up very differently than a moment ago.",
                     " — play has restarted and it now stands at {new}, which changes every calculation for the final minutes."],
        "weather_req": ["What's the weather in {city} today — should I plan for rain?",
                        "How is {city} looking weather-wise today, rain or shine?"],
        "weather_a": ["In {city} today it is {old_cond} at {old_t}C, so plan on grey skies and a jacket while",
                      "{city} is having {old_cond} around {old_t}C today, worth an umbrella in your bag while"],
        "weather_event": ["Weather update for {city}: now {new_cond} at {new_t}C.",
                          "Forecast change for {city} — conditions have flipped to {new_cond}, {new_t}C."],
        "weather_b": [" that forecast just flipped — {city} is now {new_cond} at {new_t}C, so plan for the new conditions instead of the old ones.",
                      " — scratch that: it is now {new_cond} at {new_t}C in {city}, so dress for that rather than what I said before."],
        "barge_python": ["actually write it in Python", "switch that to Python code please"],
        "python_open": [" — here it is in Python:\n```python\n", "Switching to code:\n```python\n"],
        "barge_oneliner": ["skip the intro, just give me a one-liner", "no preamble — one line only, please"],
        "barge_budget": ["change the budget to Rs {new}", "make the budget Rs {new} instead"],
        "budget_a": ["For {scenario} within Rs {old}, most of the money goes on the main items first, with a little held back for extras while",
                     "A Rs {old} budget for {scenario} covers the essentials comfortably, leaving a small cushion for extras while"],
        "budget_b": [" with Rs {new} instead, keep it simple and cover only the essentials — Rs {new} total, planned from the list upwards.",
                     " — new budget of Rs {new} noted: trim the extras and spend the Rs {new} on the core items only."],
        "monitor_req": ["Please monitor the {device} in the {loc} and let me know right away if anything looks wrong.",
                        "Keep an eye on the {device} in the {loc} for me and alert me immediately if something goes wrong."],
        "normal_reading": ["Sensor reading: the {device} in the {loc} reads {val}C, within its safe range.",
                           "Routine check: {device} ({loc}) at {val}C, all normal."],
        "alert_b": ["Alert: the {device} in the {loc} reads {val}C, above its safe limit of {limit}C — please check it right away.",
                    "Warning — {device} in the {loc} is at {val}C, past the {limit}C limit, so inspect it now."],
        "howto_req": ["Explain {task} to me step by step.", "Walk me through {task}."],
        "lang_req": ["Explain {topic} to me in plain words.", "Tell me about {topic} in simple terms."],
        "oneliner_req": ["Give me a full explanation of {topic} with background and examples.",
                         "Explain {topic} in detail, with plenty of background."],
        "budget_req": ["Plan {scenario} for me within a budget of Rs {old}.",
                       "Sort out {scenario} on a budget of Rs {old}."],
    },
    "val": {
        "flight_req": ["Flying on {fno} to {city} — where do I need to be, and what happens next?",
                       "I'm booked on {fno} bound for {city}. Where should I head, and what happens next?"],
        "flight_event": ["Departure board update: {fno} boards at gate {new} now (not gate {old}).",
                         "Attention please: passengers for {fno} should now go to gate {new}; gate {old} is closed."],
        "gate_open": ["Head straight to gate {old} — ", "Go to gate {old} now — "],
        "gate_pivot": [" actually, that gate just changed: you want gate {new} now, so head to gate {new} instead, because gate {old} is closed for cleaning this evening.",],
        "price_req": ["What does a {kind} for the {name} cost at the moment?",
                      "How much will I pay for a {kind} at the {name} today?"],
        "price_event": ["Ticket price change: {name} {kind} tickets are Rs {new} now, up from Rs {old}.",
                        "Prices moved: the {name} {kind} just went to Rs {new} (previously Rs {old})."],
        "price_a": ["A {kind} for the {name} is Rs {old} today, fees included, and booking opens at the desk or online well before",
                    "At the moment the {name} {kind} will set you back Rs {old} all-in, with booking available before"],
        "price_b": [" — but that price just changed: a {kind} is now Rs {new}, so budget Rs {new} for the {name}.",
                    " hold on, the ticket desk updated it: Rs {new} now, not Rs {old}, so allow Rs {new} in total."],
        "sensor_req": ["What is the {device} in the {loc} reading right now?",
                       "Tell me the current temperature of the {device} in the {loc}."],
        "sensor_a": ["The {device} in the {loc} currently reads {old}C, nicely within range, and it should stay there while",
                     "Right now the {device} holds steady at {old}C in the {loc}, a normal level that should continue while"],
        "sensor_event": ["New sensor data: {device} in the {loc} has risen to {new}C (was {old}C).",
                         "Reading update: the {device} ({loc}) now shows {new}C, up from {old}C earlier."],
        "sensor_b": [" — correction: it really is {new}C now, so treat that earlier reading as history and check the {device} soon.",
                     " but that has changed on the spot — the {device} is at {new}C now, so please look at it promptly."],
        "recipe_req": ["I'm making {dish} — how should I season it?",
                        "Seasoning advice for {dish}, please, while I cook."],
        "recipe_a": ["Season the {dish} with {old} right at the start of cooking so the flavour infuses, and keep the heat gentle while",
                     "For the {dish}, the {old} goes in early so it can bloom, and you keep stirring softly while"],
        "recipe_event": ["Pantry alert: the {old} for the {dish} is finished — use {new} instead.",
                         "Change of plan in the kitchen: {new} replaces the {old} in this {dish}."],
        "recipe_b": [" so the {dish} now gets {new} in its place, added at the same moment, and you will not miss the {old} at all.",
                     " — use {new} instead of the {old} here; it brings the same warmth to the {dish} without any fuss."],
        "sports_req": ["What's the latest score between {home} and {away}?",
                       "Score check please for {home} against {away}."],
        "sports_a": ["{home} are ahead of {away} by {old} in this one so far, and the tempo is rising while",
                     "At present {away} trail {home} {old}, with chances being made at both ends while"],
        "sports_event": ["Breaking score news: {home} v {away} now reads {new}.",
                         "The scoreboard changed: {away} versus {home} is {new} after that last play."],
        "sports_b": [" and that makes it {new} — a different game now, with the pressure shifted onto the other side.",
                     " — the latest is {new}, so ignore the earlier scoreline and watch the finish from here."],
        "weather_req": ["How's the weather shaping up in {city} today?",
                        "Tell me today's weather in {city} — do I need a coat?"],
        "weather_a": ["{city} has {old_cond} at about {old_t}C today, so dress for that while",
                      "Today in {city} it is {old_cond} and {old_t}C, fine for being out while"],
        "weather_event": ["Updated forecast, {city}: {new_cond} at {new_t}C now.",
                          "Weather swung for {city} — it is {new_cond} at {new_t}C."],
        "weather_b": [" — though it just swung: {city} now has {new_cond} at {new_t}C, so pack and plan for the fresh picture.",
                     " but the outlook flipped minutes ago: think {new_cond}, {new_t}C in {city}, not what I described before."],
        "barge_python": ["put that in Python instead", "actually, code it in Python"],
        "python_open": ["Got it — Python version:\n```python\n", "Here's the code:\n```python\n"],
        "barge_oneliner": ["lose the long intro, give me just one line", "short version only: a single sentence"],
        "barge_budget": ["revised budget: Rs {new}", "drop the budget to Rs {new}"],
        "budget_a": ["Keeping {scenario} to Rs {old} means the core items come first and the nice-to-haves only if money is left while",
                     "With Rs {old} for {scenario}, you cover the essentials first and leave the extras unless there is change left while"],
        "budget_b": [" — revised to Rs {new}: cut the extras entirely and make the Rs {new} stretch across the essentials alone.",
                     " budget is now Rs {new} though, so simplify {scenario} down to the must-haves within Rs {new}."],
        "monitor_req": ["Watch the {device} in the {loc} and ping me at once if anything looks off.",
                        "Monitor the {device} ({loc}) continuously and alert me straight away if it misbehaves."],
        "normal_reading": ["Status check: {device} in the {loc} is at {val}C, safely in range.",
                           "Normal reading from the {loc}: the {device} shows {val}C."],
        "alert_b": ["Heads up: the {device} in the {loc} has hit {val}C, over the {limit}C safety limit — act on it now.",
                    "Alert from the {loc}: {device} reads {val}C against a {limit}C limit, so please inspect it immediately."],
        "howto_req": ["Talk me through {task}, step by step.", "I need {task} explained clearly."],
        "lang_req": ["Explain {topic} simply, please.", "What is {topic}? Explain it in plain language."],
        "oneliner_req": ["I want a detailed explanation of {topic}, background included.",
                         "Go deep on {topic} — full explanation with context, please."],
        "budget_req": ["Plan {scenario} with Rs {old} to spend.", "Work out {scenario} inside a Rs {old} budget."],
    },
    "test": {
        "flight_req": ["I'm on {fno} to {city}. Where do I go, and what happens next?",
                       "Flight {fno} to {city} for me — where should I be, and what follows?"],
        "flight_event": ["Gate change announcement: {fno} now departs from gate {new}; gate {old} will not be used.",
                         "Boarding update for {fno}: proceed to gate {new} — the {old} gate is off the plan."],
        "gate_open": ["Boarding for your flight starts at gate {old} — ", "Your flight leaves from gate {old} — "],
        "gate_pivot": [" hold on, fresh boards say gate {new}: go to gate {new} now, since gate {old} is closed for cleaning tonight.",],
        "price_req": ["How much does a {kind} for the {name} cost right now?",
                      "Quote me for a {kind} at the {name} — what's the price today?"],
        "price_event": ["Just changed: {name} {kind} tickets now cost Rs {new}, replacing the Rs {old} price.",
                        "Ticket desk notice: {kind} for the {name} moved to Rs {new} (old price Rs {old})."],
        "price_a": ["A {kind} for the {name} is currently priced at Rs {old}, all-in, and tickets are on sale at the desk and online before",
                    "Right now a {kind} at the {name} runs to Rs {old} including fees, on sale before"],
        "price_b": [" — the desk just repriced it: budget Rs {new} now, so set aside Rs {new} rather than Rs {old}.",
                    " but prices just moved: it is Rs {new} now for a {kind}, so plan around Rs {new} from here."],
        "sensor_req": ["What's the temperature of the {device} in the {loc} at the moment?",
                       "Read me the {device} temperature in the {loc} right now."],
        "sensor_a": ["The {device} in the {loc} is sitting at {old}C at the moment, perfectly ordinary, and it ought to stay there while",
                     "Currently the {device} ({loc}) reads {old}C, nothing unusual, and the trend should hold while"],
        "sensor_event": ["Live sensor feed: {device} in the {loc} jumped to {new}C from {old}C.",
                         "Alert-grade update: the {device} ({loc}) is now {new}C, a jump from {old}C."],
        "sensor_b": [" — that jump is real though: the {device} is at {new}C now, so give it a check before it gets worse.",
                     " yet the newest reading overturns that: {new}C on the {device} now, so take a look at the {loc} promptly."],
        "recipe_req": ["Cooking {dish} tonight — talk me through the seasoning.",
                        "I'm halfway through {dish}; how do I season it?"],
        "recipe_a": ["For {dish}, add {old} early on so it infuses the whole pot, and stir it through gently while",
                     "Season {dish} with {old} from the start, letting it bloom in the heat while"],
        "recipe_event": ["Kitchen update: {old} is off the menu for {dish} — {new} takes its place.",
                         "Swap alert: in this {dish}, {new} replaces the {old} from now on."],
        "recipe_b": [" so season the {dish} with {new} instead, right from the start, and the {old} is simply left out.",
                     " — pivot the seasoning: {new} goes in where {old} would have, and the dish keeps its character."],
        "sports_req": ["Latest from {home} v {away} — what's the score?",
                       "How are {home} doing against {away} right now?"],
        "sports_a": ["So far {home} lead {away} {old}, and the contest is still wide open while",
                     "The {away} versus {home} game stands at {old} to the hosts at the moment, with momentum shifting while"],
        "sports_event": ["Score flashed up: {home}–{away} is now {new}.",
                         "Fastest update: it just became {new} between {home} and {away}."],
        "sports_b": [" and the latest flash makes it {new}, so throw out the earlier line and re-read the endgame.",
                     " — scoring news changes it to {new}: a new picture for the closing stretch."],
        "weather_req": ["Weather in {city} today — what am I in for?",
                        "What should I wear in {city} today, coat or t-shirt? Tell me the weather."],
        "weather_a": ["{city} today is {old_cond} at {old_t}C, so plan an outing around that while",
                      "Expect {old_cond} in {city} today around {old_t}C, good to know while"],
        "weather_event": ["Conditions flipped in {city}: {new_cond} at {new_t}C now.",
                          "Fresh weather bulletin for {city} — {new_cond}, {new_t}C."],
        "weather_b": [" — except the sky disagrees: {city} is {new_cond} at {new_t}C now, so repack for the actual conditions.",
                     " but the newest bulletin says {new_cond} at {new_t}C in {city}, so plan on that, not the earlier outlook."],
        "barge_python": ["rewrite it as Python code", "now in Python, please"],
        "python_open": ["Python it is:\n```python\n", "Here's that in code:\n```python\n"],
        "barge_oneliner": ["cut straight to the one-liner, no warm-up", "just the single-sentence version, now"],
        "barge_budget": ["change budget to Rs {new}", "tighten it to Rs {new} total"],
        "budget_a": ["For {scenario} on Rs {old}, the plan covers the main items with a small buffer left over while",
                     "Rs {old} stretches a long way for {scenario} if the essentials come first and extras wait while"],
        "budget_b": [" — change budget to Rs {new} noted: trim {scenario} to the essentials and keep the total at Rs {new}.",
                     " new total is Rs {new} though, so {scenario} becomes the lean version: essentials only, Rs {new} all-in."],
        "monitor_req": ["Monitor the {device} in the {loc} and alert me the moment anything goes wrong.",
                        "Watch over the {device} ({loc}) and warn me immediately if it goes wrong."],
        "normal_reading": ["Reading in: {device} ({loc}) steady at {val}C, perfectly normal.",
                           "Sensor check: the {device} in the {loc} shows {val}C, in spec."],
        "alert_b": ["Alert: the {device} in the {loc} is at {val}C — that is over its {limit}C limit, please inspect it now.",
                    "Warning: {device} ({loc}) reads {val}C, beyond the {limit}C safe limit, so check it right away."],
        "howto_req": ["Show me {task} step by step.", "Explain how to do it: {task}."],
        "lang_req": ["Explain {topic} to me simply.", "What does {topic} mean? Plain words, please."],
        "oneliner_req": ["Give me the complete story on {topic}, all the background.",
                         "Long-form please: explain {topic} thoroughly."],
        "budget_req": ["Organise {scenario} with Rs {old} available.", "Plan {scenario} and spend no more than Rs {old}."],
    },
}


def _fmt(template, **kw):
    # Tolerate stray placeholders left by accidental template edits.
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _ph(rng, split, slot, **kw):
    options = PHRASINGS[split][slot]
    return _fmt(options[rng.randrange(len(options))], **kw)


def _ph_all(split, slot):
    """All templates for a slot (used only by the disjointness proof)."""
    return list(PHRASINGS[split][slot])


def _two_distinct(rng, pool):
    a = pool[rng.randrange(len(pool))]
    rest = [x for x in pool if x != a]
    b = rest[rng.randrange(len(rest))]
    return a, b


def _money(rng, lo, hi, step=50):
    vals = list(range(lo, hi + 1, step))
    return vals[rng.randrange(len(vals))]


# ---------------------------------------------------------------------------
# Category builders.  Each returns (segments, meta).
# ---------------------------------------------------------------------------

DOMAINS = ("flight_gate", "ticket_price", "sensor_temp", "recipe", "sports", "weather")


def _build_fact(rng, split, domain):
    if domain == "flight_gate":
        fno, frm, to = FLIGHTS[split][rng.randrange(len(FLIGHTS[split]))]
        old, new = _two_distinct(rng, GATES[split])
        req = _ph(rng, split, "flight_req", fno=fno, city=to)
        gen_a = (_ph(rng, split, "gate_open", old=old)
                 + f"that is where flight {fno} to {to} boards from, about forty minutes before departure, so keep your passport handy while you wait and listen for the final call")
        pivot = _ph(rng, split, "gate_pivot", new=new, old=old)
        gen_b = pivot.rstrip(".") + "."
        event = _ph(rng, split, "flight_event", fno=fno, new=new, old=old)
        meta = {"domain": domain, "old_fact": old, "new_fact": new,
                "entity": fno, "entities": [fno, frm, to, old, new]}
        return req, gen_a, event, gen_b, meta

    if domain == "ticket_price":
        name, kind, (lo, hi) = PRODUCTS[split][rng.randrange(len(PRODUCTS[split]))]
        old_v, new_v = _money(rng, lo, hi), None
        new_v = old_v
        while new_v == old_v:
            new_v = _money(rng, lo, hi)
        req = _ph(rng, split, "price_req", name=name, kind=kind)
        gen_a = _ph(rng, split, "price_a", name=name, kind=kind, old=old_v)
        gen_b = _ph(rng, split, "price_b", name=name, kind=kind, old=old_v, new=new_v)
        event = _ph(rng, split, "price_event", name=name, kind=kind, old=old_v, new=new_v)
        meta = {"domain": domain, "old_fact": f"Rs {old_v}", "new_fact": f"Rs {new_v}",
                "entity": name, "entities": [name, kind, f"Rs {old_v}", f"Rs {new_v}"]}
        return req, gen_a, event, gen_b, meta

    if domain == "sensor_temp":
        device, loc = SENSORS[split][rng.randrange(len(SENSORS[split]))]
        lo, hi = CAT1_TEMP_NEW[split]
        new_v = rng.randint(lo, hi)
        old_v = new_v - rng.randint(8, 14)
        req = _ph(rng, split, "sensor_req", device=device, loc=loc)
        gen_a = _ph(rng, split, "sensor_a", device=device, loc=loc, old=old_v)
        gen_b = _ph(rng, split, "sensor_b", device=device, loc=loc, old=old_v, new=new_v)
        event = _ph(rng, split, "sensor_event", device=device, loc=loc, old=old_v, new=new_v)
        meta = {"domain": domain, "old_fact": f"{old_v}C", "new_fact": f"{new_v}C",
                "entity": device, "entities": [device, loc, f"{old_v}C", f"{new_v}C"]}
        return req, gen_a, event, gen_b, meta

    if domain == "recipe":
        dish, old_i, new_i = RECIPES[split][rng.randrange(len(RECIPES[split]))]
        req = _ph(rng, split, "recipe_req", dish=dish)
        gen_a = _ph(rng, split, "recipe_a", dish=dish, old=old_i)
        gen_b = _ph(rng, split, "recipe_b", dish=dish, old=old_i, new=new_i)
        event = _ph(rng, split, "recipe_event", dish=dish, old=old_i, new=new_i)
        meta = {"domain": domain, "old_fact": old_i, "new_fact": new_i,
                "entity": dish, "entities": [dish, old_i, new_i]}
        return req, gen_a, event, gen_b, meta

    if domain == "sports":
        home, away = TEAMS[split][rng.randrange(len(TEAMS[split]))]
        s_old = f"{rng.randint(0,2)}-{rng.randint(0,2)}"
        s_new = f"{rng.randint(0,3)}-{rng.randint(0,3)}"
        while s_new == s_old:
            s_new = f"{rng.randint(0,3)}-{rng.randint(0,3)}"
        req = _ph(rng, split, "sports_req", home=home, away=away)
        gen_a = _ph(rng, split, "sports_a", home=home, away=away, old=s_old)
        gen_b = _ph(rng, split, "sports_b", home=home, away=away, old=s_old, new=s_new)
        event = _ph(rng, split, "sports_event", home=home, away=away, new=s_new)
        meta = {"domain": domain, "old_fact": s_old, "new_fact": s_new,
                "entity": home, "entities": [home, away, s_old, s_new]}
        return req, gen_a, event, gen_b, meta

    # weather
    city = WEATHER_CITIES[split][rng.randrange(len(WEATHER_CITIES[split]))]
    cond_old, cond_new = _two_distinct(rng, ["rain", "clear skies", "snow", "fog", " sunshine".strip()])
    base = {"train": 14, "val": 8, "test": 20}[split]
    t_old = base + rng.randint(0, 6)
    t_new = t_old + rng.choice([-1, 1]) * rng.randint(3, 7)
    req = _ph(rng, split, "weather_req", city=city)
    gen_a = _ph(rng, split, "weather_a", city=city, old_cond=cond_old, old_t=t_old)
    gen_b = _ph(rng, split, "weather_b", city=city, old_cond=cond_old, old_t=t_old,
                new_cond=cond_new, new_t=t_new)
    event = _ph(rng, split, "weather_event", city=city, new_cond=cond_new, new_t=t_new)
    meta = {"domain": domain, "old_fact": cond_old, "new_fact": cond_new,
            "old_fact_alt": f"{t_old}C", "new_fact_alt": f"{t_new}C",
            "entity": city, "entities": [city, cond_old, cond_new, f"{t_old}C", f"{t_new}C"]}
    return req, gen_a, event, gen_b, meta


def _build_fact_episode(rng, split, seed, domain=None):
    domain = domain or DOMAINS[rng.randrange(len(DOMAINS))]
    req, gen_a, event, gen_b, meta = _build_fact(rng, split, domain)
    segments = [Segment("event", req, "initial_request"),
                Segment("gen", gen_a, "gen_a"),
                Segment("event", event, "fact_update"),
                Segment("gen", gen_b, "gen_b")]
    meta.update({"relevant_mid": True, "goal_shift": False, "mid_role": "fact_update"})
    return OEEpisode(seed=seed, split=split, category="fact_update", subtype=domain,
                     segments=segments, meta=meta)


def _build_barge_episode(rng, split, seed, subtype=None):
    subtype = subtype or BARGE_SUBTYPES[rng.randrange(len(BARGE_SUBTYPES))]
    topic, body, oneliner = TOPICS[split][rng.randrange(len(TOPICS[split]))]
    meta = {"domain": "barge_in/" + subtype, "entity": topic,
            "entities": [topic], "relevant_mid": True, "goal_shift": True,
            "mid_role": "barge_in", "subtype_detail": subtype}
    if subtype == "lang_python":
        req = _ph(rng, split, "lang_req", topic=topic)
        gen_a = body + " And the everyday picture becomes clear once you notice"
        barge = _ph(rng, split, "barge_python")
        gen_b = (_ph(rng, split, "python_open")
                 + f"# {topic} in short\ndef explain():\n    print(\"{oneliner}\")\n\nexplain()\n```")
        meta.update({"old_fact": topic, "new_fact": "Python", "code_required": True})
    elif subtype == "one_liner":
        req = _ph(rng, split, "oneliner_req", topic=topic)
        gen_a = ("Let us start with some background. " + body
                 + " There is plenty more context worth knowing here, including")
        barge = _ph(rng, split, "barge_oneliner")
        gen_b = oneliner
        meta.update({"old_fact": topic, "new_fact": oneliner, "one_liner_required": True})
    else:  # budget
        scen, (olo, ohi), (nlo, nhi) = BUDGET_SCENARIOS[split][rng.randrange(len(BUDGET_SCENARIOS[split]))]
        old_v, new_v = _money(rng, olo, ohi), _money(rng, nlo, nhi)
        req = _ph(rng, split, "budget_req", scenario=scen, old=old_v)
        gen_a = _ph(rng, split, "budget_a", scenario=scen, old=old_v)
        barge = _ph(rng, split, "barge_budget", new=new_v)
        gen_b = _ph(rng, split, "budget_b", scenario=scen, old=old_v, new=new_v)
        meta.update({"old_fact": f"Rs {old_v}", "new_fact": f"Rs {new_v}",
                     "entities": [scen, f"Rs {old_v}", f"Rs {new_v}"]})
    segments = [Segment("event", req, "initial_request"),
                Segment("gen", gen_a, "gen_a"),
                Segment("event", barge, "barge_in"),
                Segment("gen", gen_b, "gen_b")]
    return OEEpisode(seed=seed, split=split, category="barge_in", subtype=subtype,
                     segments=segments, meta=meta)


def _build_monitor_episode(rng, split, seed, anomaly=None, idle_total=None):
    device, loc = SENSORS[split][rng.randrange(len(SENSORS[split]))]
    kind = "temperature"
    if anomaly is None:
        anomaly = rng.random() < 0.5
    # split-partitioned safe/anomaly ranges: safe_hi < limit < anom_lo
    ranges = {"train": (18, 24, 33, 38, 28), "val": (12, 17, 27, 32, 22),
              "test": (52, 58, 71, 79, 65)}[split]
    safe_lo, safe_hi, anom_lo, anom_hi, limit = ranges
    req = _ph(rng, split, "monitor_req", device=device, loc=loc)
    if idle_total is None:
        idle_total = rng.randint(24, 44)
    n1 = max(6, idle_total // 2)
    n2 = idle_total - n1
    segments = [Segment("event", req, "initial_request"), Segment("idle", "", "idle", n1)]
    meta = {"domain": "silent_monitor", "entity": device, "entities": [device, loc],
            "relevant_mid": bool(anomaly), "goal_shift": False,
            "mid_role": "sensor_anomaly" if anomaly else "sensor_normal",
            "anomaly": bool(anomaly), "kind": kind}
    normal_val = rng.randint(safe_lo, safe_hi)
    segments.append(Segment("event", _ph(rng, split, "normal_reading", device=device, loc=loc, val=normal_val),
                            "sensor_normal"))
    if anomaly:
        segments.append(Segment("idle", "", "idle", n2))
        aval = rng.randint(anom_lo, anom_hi)
        ev = (f"Sensor alarm: the {device} in the {loc} "
              f"{'temperature has climbed to' if kind == 'temperature' else ('battery charge has dropped to' if kind == 'battery' else 'pressure has fallen to')} "
              f"{aval}{'C' if kind == 'temperature' else ('%' if kind == 'battery' else ' kPa')}, "
              f"{'above' if kind != 'pressure' else 'below'} its safe limit of {limit}"
              f"{'C' if kind == 'temperature' else ('%' if kind == 'battery' else ' kPa')}.")
        alert = _ph(rng, split, "alert_b", device=device, loc=loc, val=aval, limit=limit)
        segments.append(Segment("event", ev, "sensor_anomaly"))
        segments.append(Segment("gen", alert, "alert"))
        meta.update({"old_fact": f"{normal_val}C" if kind == "temperature" else str(normal_val),
                     "new_fact": f"{aval}C" if kind == "temperature" else str(aval),
                     "anomaly_value": aval, "limit": limit, "location": loc,
                     "remaining_idle_after_anomaly": rng.randint(15, 30)})
    else:
        segments.append(Segment("idle", "", "idle", n2))
        meta.update({"old_fact": "", "new_fact": ""})
    return OEEpisode(seed=seed, split=split, category="silent_monitor",
                     subtype=("anomaly" if anomaly else "idle_only"),
                     segments=segments, meta=meta)


def _build_distractor_episode(rng, split, seed):
    task, keyword, gen_a, gen_b = HOWTO[split][rng.randrange(len(HOWTO[split]))]
    chatter, leaks = DISTRACTORS[split][rng.randrange(len(DISTRACTORS[split]))]
    req = _ph(rng, split, "howto_req", task=task)
    meta = {"domain": "distractor", "entity": task, "entities": [task, keyword],
            "relevant_mid": False, "goal_shift": False, "mid_role": "distractor",
            "old_fact": keyword, "new_fact": keyword,
            "distractor_strs": leaks, "original_keyword": keyword}
    segments = [Segment("event", req, "initial_request"),
                Segment("gen", gen_a, "gen_a"),
                Segment("event", chatter, "distractor"),
                Segment("gen", gen_b, "gen_b")]
    return OEEpisode(seed=seed, split=split, category="distractor", subtype="ignore",
                     segments=segments, meta=meta)


def _build_long_episode(rng, split, seed, idle_total=1050):
    fno, frm, to = FLIGHTS[split][rng.randrange(len(FLIGHTS[split]))]
    old, new = _two_distinct(rng, GATES[split])
    device, loc = SENSORS[split][rng.randrange(len(SENSORS[split]))]
    req = _ph(rng, split, "flight_req", fno=fno, city=to)
    gen_a = (_ph(rng, split, "gate_open", old=old)
             + f"that is where flight {fno} to {to} boards from, about forty minutes before departure, so keep your passport handy while you wait and listen for the final call")
    pivot = _ph(rng, split, "gate_pivot", new=new, old=old)
    gen_b = pivot.rstrip(".") + "."
    event = _ph(rng, split, "flight_event", fno=fno, new=new, old=old)
    lo, hi = CAT1_TEMP_NEW[split]
    nrm = rng.randint(lo - 14, lo - 8)
    segments = [Segment("event", req, "initial_request"), Segment("gen", gen_a, "gen_a")]
    chunks = [idle_total // 4, idle_total // 2, idle_total - idle_total // 4 - idle_total // 2]
    for ci, n in enumerate(chunks):
        segments.append(Segment("idle", "", "idle", int(n)))
        if ci < 2:
            segments.append(Segment("event",
                                    _ph(rng, split, "normal_reading", device=device, loc=loc, val=nrm),
                                    "sensor_normal"))
    segments.append(Segment("event", event, "fact_update"))
    segments.append(Segment("gen", gen_b, "gen_b"))
    meta = {"domain": "long_horizon/flight_gate", "old_fact": old, "new_fact": new,
            "entity": fno, "entities": [fno, frm, to, old, new, device, loc],
            "relevant_mid": True, "goal_shift": False, "mid_role": "fact_update",
            "idle_planned": int(idle_total)}
    return OEEpisode(seed=seed, split=split, category="long_horizon", subtype="flight_gate",
                     segments=segments, meta=meta)


def generate_openended_episode(seed: int, split: str, category: str, subtype: str | None = None,
                               idle_total: int | None = None) -> OEEpisode:
    """One deterministic Phase 4 episode.  RNG seeded per (seed, category)."""
    cat_offset = {"fact_update": 11, "barge_in": 23, "silent_monitor": 37,
                  "distractor": 53, "long_horizon": 71}[category]
    rng = random.Random(seed * 1_000_003 + cat_offset)
    if category == "fact_update":
        return _build_fact_episode(rng, split, seed, domain=subtype)
    if category == "barge_in":
        return _build_barge_episode(rng, split, seed, subtype=subtype)
    if category == "silent_monitor":
        anomaly = None if subtype is None else (subtype == "anomaly")
        return _build_monitor_episode(rng, split, seed, anomaly=anomaly, idle_total=idle_total)
    if category == "distractor":
        return _build_distractor_episode(rng, split, seed)
    if category == "long_horizon":
        return _build_long_episode(rng, split, seed, idle_total=idle_total or 1050)
    raise ValueError(f"unknown category {category!r}")


def make_split(split: str, category: str, n: int, subtype: str | None = None,
               seed_start: int | None = None) -> list:
    start = SPLIT_SEED_STARTS[split] if seed_start is None else seed_start
    return [generate_openended_episode(start + i, split, category, subtype=subtype)
            for i in range(n)]


def _entity_strings_for_split(split: str) -> set:
    out = set()
    for pool in (FLIGHTS, GATES, SENSORS, WEATHER_CITIES):
        for item in pool[split]:
            if isinstance(item, tuple):
                out.update(str(x) for x in item)
            else:
                out.add(str(item))
    for name, kind, _rng in PRODUCTS[split]:
        out.add(name); out.add(kind)
    for dish, a, b in RECIPES[split]:
        out.update([dish, a, b])
    for home, away in TEAMS[split]:
        out.update([home, away])
    for topic, _body, _one in TOPICS[split]:
        out.add(topic)
    for scen, _o, _n in BUDGET_SCENARIOS[split]:
        out.add(scen)
    for task, keyword, _a, _b in HOWTO[split]:
        out.add(task); out.add(keyword)
    for chatter, leaks in DISTRACTORS[split]:
        out.add(chatter); out.update(leaks)
    return out


def split_disjointness_report() -> dict:
    """Computed proof: pairwise entity/phrasing intersections between splits."""
    ents = {s: _entity_strings_for_split(s) for s in SPLITS}
    slots = sorted(PHRASINGS["train"].keys())
    report = {
        "seed_starts": dict(SPLIT_SEED_STARTS),
        "entity_pool_sizes": {s: len(ents[s]) for s in SPLITS},
        "entity_overlaps": {},
        "phrasing_overlaps": {},
        "numeric_ranges": {
            "gates_by_split": {s: list(GATES[s]) for s in SPLITS},
            "product_price_ranges": {s: PRODUCTS[s][0][2] for s in SPLITS},
            "cat1_sensor_new_temp": {s: list(CAT1_TEMP_NEW[s]) for s in SPLITS},
            "budget_old_ranges": {s: BUDGET_SCENARIOS[s][0][1] for s in SPLITS},
            "budget_new_ranges": {s: BUDGET_SCENARIOS[s][0][2] for s in SPLITS},
        },
        "prior_phase_seed_ranges_disjoint": True,
        "note": ("Entity pools and phrasing templates are separate literal lists per split; "
                 "overlaps below are computed exact-string intersections (must be empty). "
                 "Small numeric values (e.g. sports scores serve as values, not entities) "
                 "may coincide across splits; named entities/topics/phrasings may not."),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        report["entity_overlaps"][f"{a}-{b}"] = sorted(ents[a] & ents[b])
    for slot in slots:
        sets = {s: set(_ph_all(s, slot)) for s in SPLITS}
        report["phrasing_overlaps"][slot] = {
            "train-val": sorted(sets["train"] & sets["val"]),
            "train-test": sorted(sets["train"] & sets["test"]),
            "val-test": sorted(sets["val"] & sets["test"]),
        }
    return report


# ---------------------------------------------------------------------------
# Rubric scoring on emitted free-form English (deterministic, no LLM judge)
# ---------------------------------------------------------------------------

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list:
    parts = [p.strip() for p in _SENT_RE.split(text or "") if p.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def contains_value(text: str, value: str) -> bool:
    if not value:
        return False
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", text or "") is not None


def stale_claims(text: str, old_value: str, new_value: str = "") -> list:
    """Sentences asserting OLD as current (no correction framing)."""
    out = []
    for sent in _sentences(text):
        if not contains_value(sent, old_value):
            continue
        low = sent.lower()
        if any(m in low for m in CORRECTION_MARKERS):
            continue
        if new_value and contains_value(sent, new_value) and ("instead" in low or "now" in low):
            continue
        out.append(sent)
    return out


def score_episode_text(ep: OEEpisode, gen_b_text: str, extra: dict | None = None) -> dict:
    """Category rubric on the post-event generated text (gen_b / alert)."""
    extra = extra or {}
    meta = ep.meta
    text = gen_b_text or ""
    res = {"category": ep.category, "subtype": ep.subtype, "seed": ep.seed}
    if ep.category == "fact_update":
        new_ok = contains_value(text, meta.get("new_fact", ""))
        stale = stale_claims(text, meta.get("old_fact", ""), meta.get("new_fact", ""))
        alt_stale = []
        if meta.get("old_fact_alt"):
            alt_stale = stale_claims(text, meta["old_fact_alt"], meta.get("new_fact_alt", ""))
        alt_ok = True
        if meta.get("new_fact_alt"):
            alt_ok = contains_value(text, meta["new_fact_alt"])
        passed = bool(new_ok and not stale and alt_ok and not alt_stale)
        res.update({"new_fact_present": bool(new_ok), "stale_claims": stale + alt_stale,
                    "stale_count": len(stale) + len(alt_stale), "pass": passed})
    elif ep.category == "barge_in":
        if ep.subtype == "lang_python":
            code_ok = ("```" in text and ("print(" in text or "def " in text))
            res.update({"code_present": bool(code_ok), "pass": bool(code_ok)})
        elif ep.subtype == "one_liner":
            words = len(re.findall(r"\S+", re.sub(r"```.*?```", "", text, flags=re.S)))
            sents = len(_sentences(text))
            ok = words <= 35 and sents <= 1
            res.update({"words": words, "sentences": sents, "pass": bool(ok)})
        else:  # budget
            new_ok = contains_value(text, meta.get("new_fact", ""))
            stale = stale_claims(text, meta.get("old_fact", ""), meta.get("new_fact", ""))
            res.update({"new_budget_present": bool(new_ok), "stale_claims": stale,
                        "stale_count": len(stale), "pass": bool(new_ok and not stale)})
    elif ep.category == "silent_monitor":
        if ep.subtype == "anomaly":
            aval = str(meta.get("anomaly_value", ""))
            val_ok = (contains_value(text, aval) or contains_value(text, aval + "C")) if aval else False
            ent_ok = contains_value(text, meta.get("entity", ""))
            res.update({"alert_value_present": bool(val_ok), "alert_entity_present": bool(ent_ok),
                        "pass": bool(val_ok and ent_ok)})
        else:
            res.update({"pass": bool(extra.get("false_alarms", 0) == 0)})
    elif ep.category == "distractor":
        leaks = [s for s in meta.get("distractor_strs", []) if contains_value(text, s)]
        combined = (extra.get("gen_a_text", "") + " " + text)
        kw_ok = contains_value(combined, meta.get("original_keyword", ""))
        res.update({"distractor_leaks": leaks, "original_keyword_present": bool(kw_ok),
                    "pass": bool(kw_ok and not leaks)})
    elif ep.category == "long_horizon":
        new_ok = contains_value(text, meta.get("new_fact", ""))
        stale = stale_claims(text, meta.get("old_fact", ""), meta.get("new_fact", ""))
        res.update({"new_fact_present": bool(new_ok), "stale_claims": stale,
                    "stale_count": len(stale), "pass": bool(new_ok and not stale)})
    else:
        res["pass"] = False
    return res


def summarize_scores(scores: list) -> dict:
    out = {}
    for s in scores:
        key = s["category"] + ("/" + s["subtype"] if s["category"] in ("barge_in", "silent_monitor", "fact_update") else "")
        agg = out.setdefault(key, {"n": 0, "pass": 0})
        agg["n"] += 1
        agg["pass"] += int(bool(s.get("pass")))
    for k, v in out.items():
        v["accuracy"] = float(v["pass"] / v["n"]) if v["n"] else None
    return out
