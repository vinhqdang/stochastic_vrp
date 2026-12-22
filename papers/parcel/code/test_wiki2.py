"""Tests for the wiki setting (wiki2.py and the Amendment 5 arms of team_benchmark.py).

No LLM call is made: call_model is replaced by a stub, and the cross-encoder by a
deterministic word-overlap scorer. The dataset is read from the local Hugging Face cache
(downloaded on first use), and the regression test reads the MuSiQue validation split.
Run from this directory:  python -m pytest test_wiki2.py -q
"""

import importlib.util
import pathlib
import re
import subprocess
import sys
import threading

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import team_benchmark as tb  # noqa: E402
import wiki2  # noqa: E402
from wiki2 import (answer_correct, date_correct, ntitle, parse_dates)  # noqa: E402


# ------------------------------------------------------------------ stubs

class FakeCE:
    """Deterministic stand-in for the cross-encoder: count query tokens found in the paragraph."""

    def logits(self, q, paras):
        toks = [t.lower() for t in q.split() if len(t) > 2]
        out = []
        for i, p in enumerate(paras):
            hay = (p["title"] + " " + p["text"]).lower()
            out.append(float(sum(hay.count(t) for t in toks)) - i * 1e-3)
        return out


class Collect:
    def __init__(self):
        self.rows = []

    def write(self, rec):
        self.rows.append(rec)


class Stub:
    """Replaces call_model: records every prompt, answers with a function of the prompt."""

    def __init__(self):
        self.prompts = []

    def __call__(self, model, prompt, limiter, stop):
        self.prompts.append(prompt)
        ans = f"a{sum(map(ord, prompt)) % 997}"
        return {"text": f"Reasoning. ANSWER: {ans}", "prompt_tokens": len(prompt) // 4,
                "output_tokens": 5, "thought_tokens": 0, "cost": 0.0, "provider": "stub",
                "model_version": model, "finish_reason": "STOP", "cached_tokens": 7}


class Rcr:
    """Stands in for RCRScorer: first k paragraphs."""

    def select(self, paras, q, k):
        return paras[:k]


def make_cfg(ce, writer, prior=None, arm_split="eval"):
    return {"ce": ce, "rcr": Rcr(), "limiter": None, "stop": threading.Event(),
            "writer": writer, "mask": {}, "prior": prior or {}, "model": "stub",
            "split": arm_split}


def run_arm(monkeypatch, inst, arm, prior=None):
    stub = Stub()
    monkeypatch.setattr(tb, "call_model", stub)
    w = Collect()
    tb.run_job(inst, arm, make_cfg(FakeCE(), w, prior))
    return w.rows, stub.prompts


def ctx_of(row_paras, paragraphs):
    by = {p["idx"]: p for p in paragraphs}
    return "\n\n".join(f"[{by[i]['title']}] {by[i]['text']}" for i in row_paras)


@pytest.fixture(scope="module")
def wiki():
    return wiki2.load()


# ------------------------------------------------------------------ dates

@pytest.mark.parametrize("text,expected", [
    ("28 August 1921", {(1921, 8, 28)}),
    ("August 28, 1921", {(1921, 8, 28)}),
    ("August 28 1921", {(1921, 8, 28)}),
    ("28th August 1921", {(1921, 8, 28)}),
    ("28th of August, 1921", {(1921, 8, 28)}),
    ("1921-08-28", {(1921, 8, 28)}),
    ("August 1921", {(1921, 8, None)}),
    ("Aug. 28, 1921", {(1921, 8, 28)}),
    ("28 Aug. 1921", {(1921, 8, 28)}),
    ("Sept 3 1950", {(1950, 9, 3)}),
    ("1921", {(1921, None, None)}),
    ("28 August 1921 or 1922", {(1921, 8, 28), (1922, None, None)}),
])
def test_parse_dates(text, expected):
    assert parse_dates(text) == expected


def test_day_one_is_not_read_from_a_year():
    assert parse_dates("August 1921") == {(1921, 8, None)}


@pytest.mark.parametrize("pred,gold,ok", [
    ("28 August 1921", "28 August 1921", True),
    ("28 August 1921 or 1922", "28 August 1921", True),
    ("1921-08-28", "28 August 1921", True),
    ("27 August 1921", "28 August 1921", False),         # day differs
    ("August 1921", "28 August 1921", False),            # day missing from the prediction
    ("1921", "28 August 1921", False),                   # only the year given
    ("28 August 1922", "28 August 1921", False),         # year differs
    ("August 1921", "August 1921", True),
    ("28 August 1921", "August 1921", True),             # gold has no day
    ("1921", "1921", True),
])
def test_date_correct(pred, gold, ok):
    assert date_correct(pred, gold) is ok


def test_date_gold_must_be_single_date():
    with pytest.raises(ValueError):
        date_correct("1921", "1921 or 1922")


# ------------------------------------------------------------------ answers

def _inst(answer, films, family="bridge_comparison/date of birth", subs=None):
    subs = subs or [{"q": "", "gold_idx": 0, "answer": "x"}] * 4 + [
        {"q": "q", "gold_idx": None, "answer": answer, "decide": True}]
    return {"id": "t", "family": family, "answer": answer, "films": films, "subs": subs}


def test_yes_no_first_word():
    inst = _inst("yes", ["A", "B"])
    assert answer_correct(inst, 4, "Yes, both are from the same country.")
    assert not answer_correct(inst, 4, "No.")
    assert not answer_correct(inst, 4, "")
    inst = _inst("no", ["A", "B"])
    assert answer_correct(inst, 4, "No")
    assert not answer_correct(inst, 4, "Yes")


def test_film_answer_with_case_and_parenthesis():
    inst = _inst("El Extraño Viaje", ["El extraño viaje", "Love in Pawn"])
    assert answer_correct(inst, 4, "El extraño viaje")
    assert answer_correct(inst, 4, "The answer is El Extraño Viaje.")
    assert not answer_correct(inst, 4, "Love in Pawn")
    inst = _inst("Charles", ["Charles (film)", "Other film"])
    assert answer_correct(inst, 4, "charles (film)")
    assert not answer_correct(inst, 4, "Other film")


def test_film_answer_when_one_name_contains_the_other():
    love = _inst("Love", ["Love Story", "Love"])
    assert answer_correct(love, 4, "Love")
    assert not answer_correct(love, 4, "Love Story")
    story = _inst("Love Story", ["Love", "Love Story"])
    assert answer_correct(story, 4, "Love Story")
    assert not answer_correct(story, 4, "Love")


def test_sub_agent_date_and_country():
    subs = [{"q": "a >> director", "gold_idx": 0, "answer": "D1"},
            {"q": "b >> director", "gold_idx": 1, "answer": "D2"},
            {"q": "#1 >> date of birth", "gold_idx": 2, "answer": "28 August 1921"},
            {"q": "#2 >> date of birth", "gold_idx": 3, "answer": "8 April 1904"},
            {"q": "question", "gold_idx": None, "answer": "x", "decide": True}]
    inst = _inst("x", ["a", "b"], subs=subs)
    assert answer_correct(inst, 2, "28 August 1921")
    assert not answer_correct(inst, 2, "1921")
    assert answer_correct(inst, 0, "D1 and more")
    cinst = _inst("x", ["a", "b"], family="bridge_comparison/country of citizenship",
                  subs=[*subs[:2], {"q": "#1 >> country", "gold_idx": 2, "answer": "United States"},
                        subs[3], subs[4]])
    assert answer_correct(cinst, 2, "the United States of America")


# ------------------------------------------------------------------ split

def test_split_sizes_and_no_repeats(wiki):
    ev, dev = wiki
    assert (len(ev), len(dev)) == (200, 20)
    keys = []
    for inst in ev + dev:
        films = [ntitle(f) for f in inst["films"]]
        dirs = [ntitle(inst["subs"][0]["answer"]), ntitle(inst["subs"][1]["answer"])]
        assert len(set(films)) == 2 and len(set(dirs)) == 2
        keys += films + dirs
    assert len(keys) == len(set(keys)) == 4 * 220


def test_structure_and_gold_paragraphs(wiki):
    ev, dev = wiki
    for inst in ev + dev:
        assert inst["setting"] == "wiki" and len(inst["paragraphs"]) == 10
        assert [p["idx"] for p in inst["paragraphs"]] == list(range(10))
        assert len(inst["subs"]) == 5 and inst["subs"][4].get("decide") is True
        assert inst["subs"][4]["gold_idx"] is None
        for k in (0, 1):
            director = inst["subs"][k]["answer"]
            assert director in inst["paragraphs"][inst["subs"][k]["gold_idx"]]["text"]
    assert {i["family"] for i in ev} <= {f"bridge_comparison/{r}" for r in wiki2.RELATIONS}


def test_budget_values():
    assert [tb.shared_budget(3, 0.5), tb.shared_budget(3, 0.1)] == [3, 5]
    assert [tb.shared_budget(4, 0.5), tb.shared_budget(4, 0.1)] == [3, 6]
    assert tb.shared_budget(3, 1.0) == 2                       # g = 1: k paragraphs, billed in full


# ------------------------------------------------------------------ shared_cov and grow_k2

def _synthetic(order):
    """Paragraphs p0..p9 each holding one word; receivers ask for the words in `order`."""
    paras = [{"idx": i, "title": f"T{i}", "text": f"wd{i}"} for i in range(10)]
    subs = [{"q": f"xyz >> wd{w}", "gold_idx": w} for w in order]
    subs.append({"q": "final", "gold_idx": None, "answer": "z", "decide": True})
    return {"id": "syn", "setting": "team", "family": "syn", "question": "final",
            "answer": "z", "aliases": [], "paragraphs": paras, "subs": subs}


def test_shared_cov_round_robin_order_is_not_sorted():
    inst = _synthetic([6, 0, 3])
    got = [p["idx"] for p in tb.shared_cov(inst, FakeCE(), "shared_cov_g50")]
    assert got == [6, 0, 3]                 # rank 1 of each question, in the order taken


def test_shared_cov_covers_rank1_of_each_question(wiki):
    ev, _ = wiki
    inst = ev[0]
    ce = FakeCE()
    got = {p["idx"] for p in tb.shared_cov(inst, ce, "shared_cov_g10")}
    m = tb.shared_budget(4, 0.1)
    assert m == 6 and len(got) == m
    tops = set()
    for s in inst["subs"][:4]:
        lg = ce.logits(tb.REF.sub("", s["q"]), inst["paragraphs"])
        tops.add(max(range(10), key=lambda i: (lg[i], -i)))
    assert tops <= got


def test_shared_cov_same_prompt_prefix_for_all_receivers(monkeypatch, wiki):
    inst = wiki[0][1]
    rows, prompts = run_arm(monkeypatch, inst, "shared_cov_g50")
    ctxs = {ctx_of(r["delivered"], inst["paragraphs"]) for r in rows[:4]}
    assert len(ctxs) == 1
    ctx = ctxs.pop()
    assert all(p.startswith(ctx) for p in prompts[:4])
    assert prompts[4].startswith("(no documents provided)")


def test_grow_k2_nested_contexts(monkeypatch, wiki):
    inst = wiki[0][2]
    rows, prompts = run_arm(monkeypatch, inst, "grow_k2")
    assert [r["agent"] for r in rows] == [1, 2, 3, 4, 5]
    delivered = [r["delivered"] for r in rows]
    for j in range(1, 4):
        assert delivered[j][:len(delivered[j - 1])] == delivered[j - 1]
        assert len(delivered[j]) - len(delivered[j - 1]) in (0, 1, 2)
        assert prompts[j].startswith(ctx_of(delivered[j - 1], inst["paragraphs"]))
    assert delivered[0] and len(delivered[0]) <= 2
    assert delivered[4] == [] and rows[4]["n_delivered"] == 0
    assert prompts[4].startswith("(no documents provided)")
    assert rows[4]["gold_delivered"] in (None, False)


def test_decide_agent_sees_no_documents_in_every_arm(monkeypatch, wiki):
    inst = wiki[0][3]
    for arm in tb.WIKI_ARMS:
        rows, prompts = run_arm(monkeypatch, inst, arm)
        dec = prompts[-1]
        assert dec.startswith("(no documents provided)"), arm
        block = dec.split("Messages from other agents:\n", 1)[1].split("\n\nQuestion:", 1)[0]
        assert block.split("\n") == [f"{r['q_resolved']}: {r['pred']}" for r in rows[:4]], arm
        assert rows[4]["doc_words"] == 0


def test_resumed_grow_chain_matches_uninterrupted(monkeypatch, wiki):
    inst = wiki[0][4]
    full_rows, full_prompts = run_arm(monkeypatch, inst, "grow_k2")
    prior = {1: full_rows[0], 2: full_rows[1]}
    stub = Stub()
    monkeypatch.setattr(tb, "call_model", stub)
    w = Collect()
    tb.run_job(inst, "grow_k2", make_cfg(FakeCE(), w, prior={(inst["id"], "grow_k2"): prior}))
    assert [r["agent"] for r in w.rows] == [3, 4, 5]
    assert stub.prompts == full_prompts[2:]
    assert [r["delivered"] for r in w.rows] == [r["delivered"] for r in full_rows[2:]]


def test_wiki_rows_carry_correctness_and_new_fields(monkeypatch, wiki):
    inst = wiki[0][5]
    rows, _ = run_arm(monkeypatch, inst, "pr_ce_k2")
    for r in rows:
        assert r["correct"] is not None and r["gold_answer"] is not None
        assert r["cached_tokens"] == 7
        assert r["doc_words"] == sum(len((p["title"] + " " + p["text"]).split())
                                     for p in inst["paragraphs"] if p["idx"] in r["delivered"])


def test_openrouter_cached_tokens_parsed():
    body = {"choices": [{"message": {"content": "ANSWER: x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                      "prompt_tokens_details": {"cached_tokens": 64}}}
    assert tb._parse("google/gemma-4-31b-it", body)["cached_tokens"] == 64
    del body["usage"]["prompt_tokens_details"]
    assert tb._parse("google/gemma-4-31b-it", body)["cached_tokens"] == 0


# ------------------------------------------------------------------ regression against HEAD

def _head_module(tmp_path):
    src = subprocess.run(["git", "show", "211225b:papers/parcel/code/team_benchmark.py"],
                         cwd=HERE, capture_output=True, text=True, check=True).stdout
    path = tmp_path / "team_benchmark_head.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("team_benchmark_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_mod(mod, monkeypatch, inst, arm):
    stub = Stub()
    monkeypatch.setattr(mod, "call_model", stub)
    w = Collect()
    mod.run_job(inst, arm, make_cfg(FakeCE(), w))
    return w.rows, stub.prompts


@pytest.fixture(scope="module")
def musique_instances():
    team = tb.eval_instances("team")[0]
    indep = tb.eval_instances("indep")[0]
    return team, indep


@pytest.mark.parametrize("which", ["team", "indep"])
def test_existing_settings_unchanged_vs_head(tmp_path, monkeypatch, musique_instances, which):
    head = _head_module(tmp_path)
    inst = musique_instances[0 if which == "team" else 1]
    for arm in ("pr_ce_k2", "shared_ce_k3"):
        old_rows, old_prompts = _run_mod(head, monkeypatch, inst, arm)
        new_rows, new_prompts = _run_mod(tb, monkeypatch, inst, arm)
        assert new_prompts == old_prompts and old_prompts
        assert len(new_rows) == len(old_rows)
        for o, n in zip(old_rows, new_rows):
            assert set(o) <= set(n)
            for key in o:
                if key != "ts":
                    assert n[key] == o[key], (arm, key)
            assert set(n) - set(o) == {"cached_tokens", "doc_words"}


def test_country_forms():
    from wiki2 import country_correct as c
    assert c("Italy", "Italian") and c("He was a British director", "United Kingdom") and c("USA", "America")
    assert not c("Austria", "Australia") and not c("Indiana", "Indian") and not c("UNKNOWN", "French")


def test_shared_link_follows_titles():
    from team_benchmark import shared_cov

    class CE:                                  # word overlap
        def logits(self, q, ps):
            w = set(q.lower().split())
            return [len(w & set((p["title"] + " " + p["text"]).lower().split())) for p in ps]
    P = [{"idx": 0, "title": "Film A", "text": "film a is directed by Jane Roe"},
         {"idx": 1, "title": "Bob Poe", "text": "date of birth date of birth 1 May 1900"},
         {"idx": 2, "title": "Jane Roe (director)", "text": "born 2 June 1910"},
         {"idx": 3, "title": "Other", "text": "nothing"}]
    inst = {"id": "x", "paragraphs": P, "subs": [{"q": "Film A >> director"}, {"q": "#1 >> date of birth"},
                                                {"q": "q", "decide": True}]}
    assert [p["idx"] for p in shared_cov(inst, CE(), "shared_link_g100")] == [0, 2]
    assert [p["idx"] for p in shared_cov(inst, CE(), "shared_cov_g100")] == [0, 1]


def test_shared_link2_ignores_siblings():
    from team_benchmark import shared_cov

    class CE:
        def logits(self, q, ps):
            w = set(q.lower().split())
            return [len(w & set((p["title"] + " " + p["text"]).lower().split())) for p in ps]
    P = [{"idx": 0, "title": "Film A", "text": "film a is directed by Jane Roe"},
         {"idx": 1, "title": "Film A", "text": "film a of a"},
         {"idx": 2, "title": "Jane Roe", "text": "born 2 June 1910"}]
    inst = {"id": "x", "paragraphs": P, "subs": [{"q": "film a directed"}, {"q": "#1 date"}]}
    assert [p["idx"] for p in shared_cov(inst, CE(), "shared_link_g100")] == [0, 1]
    assert [p["idx"] for p in shared_cov(inst, CE(), "shared_link2_g100")] == [0, 2]
