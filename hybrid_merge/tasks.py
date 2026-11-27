"""Builds the retrieval task and the format task from one pool of made-up access codes."""
import random
import zlib
from dataclasses import dataclass

CITIES = [
    "Alder Bay", "Ashcombe", "Bellmoor", "Brightwater", "Cedar Hollow", "Coldwell", "Dunmore", "Eastvale",
    "Elmstead", "Fairhaven", "Foxley", "Glenford", "Greywick", "Harrowgate", "Hollin Cross", "Ironbrook",
    "Juniper Flats", "Kingsmere", "Larchmont", "Lowmarsh", "Marbury", "Millbrook", "Northgate", "Oakfield",
    "Orrin Vale", "Pinecrest", "Quarry Hill", "Redstone", "Rookwood", "Saltmere", "Stonebridge", "Thornwood",
    "Tidewell", "Underhill", "Vexley", "Westmarch", "Whitlow", "Wrenfield", "Yarrow Creek", "Zellbrook",
]
OFFICES = ["records", "logistics", "payroll", "security", "planning", "maintenance", "research", "procurement",
           "dispatch", "compliance", "archives", "billing", "catering", "customs", "facilities", "licensing",
           "marketing", "recruiting", "shipping", "training"]
# The base model gets none of these right, so everything the format expert can do comes from fine-tuning.
FORMATS = {
    "spaced": ("Reply with the six digits separated by single spaces.", lambda c: " ".join(c)),
    "prefixed": ("Reply with CODE: followed by the six digits.", lambda c: f"CODE: {c}"),
    "bracketed": ("Reply with the six digits inside square brackets.", lambda c: f"[{c}]"),
    "paired": ("Reply with the six digits in groups of two separated by periods.",
               lambda c: f"{c[:2]}.{c[2:4]}.{c[4:]}"),
}
RETRIEVAL_FACTS = 64


@dataclass
class Item:
    task: str
    prompt: str
    target: str
    code: str
    form: str = ""


def split_cities(split):
    # Every fifth city is held out for validation and the next one for test, so no test name is seen in training.
    keep = {"train": (0, 1, 2), "val": (3,), "test": (4,)}[split]
    return [c for i, c in enumerate(CITIES) if i % 5 in keep]


def _rng(*parts):
    return random.Random(zlib.crc32("|".join(map(str, parts)).encode()))


def _facts(rng, cities, n):
    pairs = rng.sample([(c, o) for c in cities for o in OFFICES], n)
    return [(c, o, str(rng.randint(100000, 999999))) for c, o in pairs]


def _sentence(city, office, code):
    return f"The access code for the {office} office in {city} is {code}."


def _question(city, office):
    return f"Question: What is the access code for the {office} office in {city}?"


def retrieval(split, n, seed=0):
    rng, cities = _rng("retrieval", split, seed), split_cities(split)
    items = []
    for _ in range(n):
        facts = _facts(rng, cities, RETRIEVAL_FACTS)
        city, office, code = facts[rng.randrange(len(facts))]
        context = "\n".join(_sentence(*f) for f in facts)
        # The answer starts with the matching sentence, so the base model only has to look the code up. After a
        # bare "Answer:", it keeps listing facts, and the expert would mostly learn how to answer.
        cue = f"Answer: The access code for the {office} office in {city} is"
        items.append(Item("retrieval", f"{context}\n{_question(city, office)}\n{cue}", code, code))
    return items


def format_following(split, n, seed=0):
    rng, cities = _rng("format", split, seed), split_cities(split)
    forms = sorted(FORMATS)
    items = []
    for i in range(n):
        city, office, code = _facts(rng, cities, 1)[0]
        form = forms[i % len(forms)]
        instruction, render = FORMATS[form]
        prompt = f"{_sentence(city, office, code)}\n{_question(city, office)}\n{instruction}\nAnswer:"
        items.append(Item("format", prompt, render(code), code, form))
    return items


def combined(split, n, seed=0):
    # A retrieval prompt that also carries a format instruction, so one answer needs both skills. No model trains on
    # these. They only score merged models.
    rng, cities = _rng("combined", split, seed), split_cities(split)
    forms = sorted(FORMATS)
    items = []
    for i in range(n):
        facts = _facts(rng, cities, RETRIEVAL_FACTS)
        city, office, code = facts[rng.randrange(len(facts))]
        context = "\n".join(_sentence(*f) for f in facts)
        form = forms[i % len(forms)]
        instruction, render = FORMATS[form]
        cue = f"Answer: The access code for the {office} office in {city} is"
        prompt = f"{context}\n{_question(city, office)}\n{instruction}\n{cue}"
        items.append(Item("combined", prompt, render(code), code, form))
    return items


def make(task, split, n, seed=0):
    if task == "retrieval":
        return retrieval(split, n, seed)
    if task == "format":
        return format_following(split, n, seed)
    if task == "combined":
        return combined(split, n, seed)
    if task == "both":
        return retrieval(split, n, seed) + format_following(split, n, seed)
    raise ValueError(task)
