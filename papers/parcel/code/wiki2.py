"""2WikiMultihopQA bridge_comparison instances for the 'wiki' setting (Amendment 5).

Each instance is a four-agent chain plus a decide agent (agent 5):
  agent 1, 2   film >> director           (receivers of documents)
  agent 3, 4   #1 >> relation, #2 >> relation   (receivers of documents)
  agent 5      the original question from the four answers alone (no documents)

USAGE  python3 wiki2.py      prints the filter counts and the relation mix
"""

import json
import random
import re
from functools import lru_cache

from huggingface_hub import hf_hub_download
import pandas as pd

from musique_benchmark import em, norm

REPO = "xanhho/2WikiMultihopQA"
REVISION = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
RELATIONS = ("date of birth", "date of death", "country of citizenship")
DATE_RELATIONS = ("date of birth", "date of death")
N_EVAL, N_DEV = 200, 20
SEED = 1

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MON = (r"\b(january|february|march|april|may|june|july|august|september|october|"
       r"november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b\.?")
ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
DMY = re.compile(rf"\b(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?\s+(?:of\s+)?{MON}\s*,?\s*(\d{{3,4}})\b", re.I)
MDY = re.compile(rf"{MON}\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?\s*,?\s*(\d{{3,4}})\b", re.I)
MY = re.compile(rf"{MON}\s*,?\s*(\d{{3,4}})\b", re.I)
BARE_YEAR = re.compile(r"\b\d{3,4}\b")


# ------------------------------------------------------------------ dates

def _month(tok):
    return MONTHS.index(tok.lower().rstrip(".")[:3]) + 1


def parse_dates(text):
    """Set of (year, month or None, day or None) found in text. A year inside a fuller
    date is consumed by that date and is not also reported as a bare year."""
    out, s = set(), text
    for pat, fn in ((ISO, lambda m: (int(m[1]), int(m[2]), int(m[3]))),
                    (DMY, lambda m: (int(m[3]), _month(m[2]), int(m[1]))),
                    (MDY, lambda m: (int(m[3]), _month(m[1]), int(m[2]))),
                    (MY, lambda m: (int(m[2]), _month(m[1]), None))):
        for m in pat.finditer(s):
            out.add(fn(m))
        s = pat.sub(lambda m: " " * len(m.group(0)), s)
    for m in BARE_YEAR.finditer(s):
        out.add((int(m.group(0)), None, None))
    return out


def date_correct(pred, gold):
    """True if some date in pred agrees with the single gold date on year, and on month and
    day wherever the gold has them. A prediction lacking a component the gold has is wrong."""
    dates = parse_dates(gold)
    if len(dates) != 1:
        raise ValueError(f"gold {gold!r} is not a single date")
    gy, gm, gd = next(iter(dates))
    return any(y == gy and (gm is None or m == gm) and (gd is None or d == gd)
               for y, m, d in parse_dates(pred))


# ------------------------------------------------------------------ scoring

def bare(s):
    """Title without a trailing parenthesis, stripped."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", s).strip()


def ntitle(s):
    """Title key: bare(), lower-cased."""
    return bare(s).lower()


def _film_pair(inst):
    """(gold film, other film) for a film-valued answer, matched on norm(bare(.))."""
    ans = norm(bare(inst["answer"]))
    f1, f2 = inst["films"]
    if norm(bare(f1)) == ans:
        return f1, f2
    if norm(bare(f2)) == ans:
        return f2, f1
    raise ValueError(f"answer {inst['answer']!r} matches neither film in {inst['id']}")


# forms of one country; a prediction is correct if it contains any form of the gold's country
COUNTRY = [
    ("american", "america", "united states", "united states of america", "usa", "us"),
    ("british", "united kingdom", "uk", "britain", "great britain", "english", "england", "scottish", "scotland", "welsh", "wales"),
    ("italian", "italy"), ("german", "germany"), ("french", "france"), ("indian", "india"),
    ("spanish", "spain"), ("canadian", "canada"), ("australian", "australia"), ("japanese", "japan"),
    ("chinese", "china"), ("taiwanese", "taiwan"), ("south african", "south africa"), ("israeli", "israel"),
    ("russian", "russia"), ("swedish", "sweden"), ("danish", "denmark"), ("dutch", "netherlands"),
    ("mexican", "mexico"), ("polish", "poland"), ("turkish", "turkey"), ("iranian", "iran"),
    ("austrian", "austria"), ("hungarian", "hungary"), ("greek", "greece"), ("irish", "ireland")]


def country_correct(pred, gold):
    forms = next((f for f in COUNTRY if norm(gold) in f), (norm(gold),))
    return any(re.search(rf"\b{re.escape(f)}\b", norm(pred)) for f in forms)


def answer_correct(inst, j, pred):
    """Correctness of agent j (0-based; 4 is the decide agent) for prediction pred."""
    if j < 4:
        gold = inst["subs"][j]["answer"]
        if j >= 2 and inst["family"].split("/")[1] in DATE_RELATIONS:
            return date_correct(pred, gold)
        return country_correct(pred, gold) if j >= 2 else em(pred, gold)
    ans = inst["answer"]
    if norm(ans) in ("yes", "no"):
        words = norm(pred).split()
        return bool(words) and words[0] == norm(ans)
    gold, other = (bare(f) for f in _film_pair(inst))
    if norm(gold) in norm(other) or norm(other) in norm(gold):
        return norm(pred) == norm(gold)
    return em(pred, gold) and not em(pred, other)


# ------------------------------------------------------------------ data

def _supporting_titles(r):
    out = []
    for title, _ in json.loads(r["supporting_facts"]):
        if title not in out:
            out.append(title)
    return out


def _candidate(r):
    """The Amendment 5 filter; returns (evidences, supporting titles, context) or None."""
    if r["type"] != "bridge_comparison":
        return None
    ev = json.loads(r["evidences"])
    if len(ev) != 4:
        return None
    if not (ev[0][1] == ev[1][1] == "director"):
        return None
    rel = ev[2][1]
    if rel != ev[3][1] or rel not in RELATIONS:
        return None
    if ev[2][0] != ev[0][2] or ev[3][0] != ev[1][2]:
        return None
    context = json.loads(r["context"])
    titles = [t for t, _ in context]
    sup = _supporting_titles(r)
    if len(sup) != 4 or len(set(titles)) != 10 or not set(sup) <= set(titles):
        return None
    if [ntitle(t) for t in sup] != [ntitle(e[0]) for e in ev]:
        return None
    if rel in DATE_RELATIONS and not all(len(parse_dates(ev[i][2])) == 1 for i in (2, 3)):
        return None
    return ev, sup, context


def _instance(r, ev, sup, context):
    rel = ev[2][1]
    titles = [t for t, _ in context]
    idx_of = {t: i for i, t in enumerate(titles)}
    subs = [
        {"q": f"{ev[0][0]} >> director", "gold_idx": idx_of[sup[0]], "answer": ev[0][2]},
        {"q": f"{ev[1][0]} >> director", "gold_idx": idx_of[sup[1]], "answer": ev[1][2]},
        {"q": f"#1 >> {rel}", "gold_idx": idx_of[sup[2]], "answer": ev[2][2]},
        {"q": f"#2 >> {rel}", "gold_idx": idx_of[sup[3]], "answer": ev[3][2]},
        {"q": r["question"], "gold_idx": None, "answer": r["answer"], "decide": True},
    ]
    return {"id": r["_id"], "family": f"bridge_comparison/{rel}", "setting": "wiki",
            "question": r["question"], "answer": r["answer"], "aliases": [],
            "films": [ev[0][0], ev[1][0]],
            "paragraphs": [{"idx": i, "title": t, "text": " ".join(sents)}
                           for i, (t, sents) in enumerate(context)],
            "subs": subs}


@lru_cache(maxsize=1)
def load():
    """(eval, dev) lists of instances, after the greedy no-repeat selection."""
    path = hf_hub_download(REPO, "dev.parquet", repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path)
    pool = []
    for r in df.to_dict("records"):
        c = _candidate(r)
        if c is not None:
            pool.append((r, *c))
    random.Random(SEED).shuffle(pool)
    used, kept = set(), []
    for r, ev, sup, context in pool:
        films = [ntitle(ev[0][0]), ntitle(ev[1][0])]
        dirs = [ntitle(ev[0][2]), ntitle(ev[1][2])]
        if len(set(films)) < 2 or len(set(dirs)) < 2:
            continue
        if used & set(films + dirs):
            continue
        used |= set(films + dirs)
        kept.append(_instance(r, ev, sup, context))
        if len(kept) == N_EVAL + N_DEV:
            break
    return kept[:N_EVAL], kept[N_EVAL:]


def pool_size():
    """Number of rows passing the per-row filter (before the no-repeat selection)."""
    path = hf_hub_download(REPO, "dev.parquet", repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path)
    return sum(_candidate(r) is not None for r in df.to_dict("records"))


if __name__ == "__main__":
    ev_set, dev_set = load()
    print(f"filtered pool: {pool_size()} rows; kept eval {len(ev_set)}, dev {len(dev_set)}")
    rels = {}
    for inst in ev_set:
        rels[inst["family"]] = rels.get(inst["family"], 0) + 1
    for k, v in sorted(rels.items()):
        print(f"  {k}: {v}")
