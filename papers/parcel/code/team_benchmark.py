"""Relevance-routing arms on MuSiQue for the paper (EXPERIMENT_SPEC.md).

Two settings, one runner:

  indep  two independent receivers per instance (the branching families,
         no '#' references). No edges, no history.
  team   k dependent agents answer the sub-questions in order; '#j' is
         replaced by agent j's answer. The 20 paragraphs are dealt at random
         to the k agents; an arm decides which paragraphs agent j sees.
  wiki   2WikiMultihopQA bridge_comparison (wiki2.py): agents 1-2 find each
         film's director, agents 3-4 the relation of each director, and
         agent 5 (decide, no documents) answers from the four answers alone.

Eval instances come from the MuSiQue VALIDATION split (reserved for the
pre-registered run). --split dev draws from the TRAIN split pool that
rcr_baseline.train_partitions() leaves over, after the scorer and the
edge-mask chains are removed.

USAGE
  python3 team_benchmark.py --learn-mask                  # no API calls
  python3 team_benchmark.py --setting team --model gemma-4-31b-it \
          --split dev --limit 2 --arms all --tpm 14000 --out PATH
  python3 team_benchmark.py --setting team --split dev --analyze --out PATH

Records are appended to --out as JSONL, one row per (instance, arm, agent),
and the run is resumable: successful rows are never repeated, error rows are
retried. Exit code 3 means the run stopped because a daily quota ran out.
"""

import argparse
import collections
import http.client
import json
import math
import os
import pathlib
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))

from musique_benchmark import BRANCHING, _lexical, em, load_instances, norm, tokens_of  # noqa: E402
from pipeline_agents import (REF, build_prompt, bootstrap_ci, extract,  # noqa: E402
                             messages_for, referenced, resolve, sample_instances,
                             sign_flip_p, to_instance)
from rcr_baseline import RCRScorer, train_partitions, valid_chain  # noqa: E402
import wiki2  # noqa: E402

TZ = timezone(timedelta(hours=7))
DEFAULT_MODEL = "google/gemma-4-31b-it"
# OpenRouter models must be pinned to one provider; an unpinned model is refused.
OPENROUTER_PINS = {
    "google/gemma-4-31b-it": "parasail/fp8",
    "meta-llama/llama-3.3-70b-instruct": "deepinfra/turbo",
    "google/gemini-3.5-flash-lite": "google-ai-studio",
}
# send reasoning: {enabled: false} only for these. gemini-3.5-flash-lite is excluded: the
# google-ai-studio endpoint rejects it with HTTP 400 ("Reasoning is mandatory ... cannot be disabled").
REASONING_OFF_MODELS = {"google/gemma-4-31b-it"}
TRUNCATION_REASONS = {"length", "MAX_TOKENS"}  # finish reasons meaning the reply was cut off
MASK_PATH = RESULTS / "edge_static_mask.json"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_OUTPUT_TOKENS = 2000
MAX_ATTEMPTS = 6            # transient failures (5xx, network, unlabelled 429)
MAX_MINUTE_WAITS = 20       # 429s labelled PerMinute: wait, then retry
N_PER_SIZE = 60             # eval team chains per size (3 and 4 sub-questions)
B_RESAMPLES = 10000
SEED_ORDER = 1              # shuffle seed for the team chain selection

INDEP_ARMS = ["broadcast", "oracle", "none", "shared_ce_k3", "rcr_256", "rcr_512",
              "pr_lex_k3", "pr_ce_k1", "pr_ce_k2", "pr_ce_k3", "judge_k1"]
TEAM_ARMS = ["full_history", "all_docs", "edge_oracle", "edge_adaptive", "edge_static",
             "shared_ce_k3", "rcr_256", "rcr_512", "pr_lex_k3", "pr_ce_k1", "pr_ce_k2",
             "oracle"]
ANALYSIS_PAIRS = {
    "indep": [("pr_ce_k2", "shared_ce_k3"), ("pr_ce_k2", "rcr_256"), ("rcr_256", "pr_ce_k1"), ("rcr_512", "pr_ce_k2"), ("rcr_512", "shared_ce_k3"),
              ("rcr_512", "pr_ce_k3"), ("judge_k1", "pr_ce_k1"), ("pr_ce_k2", "pr_ce_k1")],
    "team": [("pr_ce_k2", "edge_adaptive"), ("pr_ce_k2", "shared_ce_k3"),
             ("pr_ce_k2", "rcr_256"), ("edge_adaptive", "edge_static"), ("edge_adaptive", "edge_oracle"),
             ("edge_oracle", "all_docs"), ("rcr_512", "pr_ce_k2"),
             ("rcr_512", "shared_ce_k3"), ("full_history", "all_docs")],
}
WIKI_ARMS = ["none", "all_docs", "oracle", "shared_ce_k3", "shared_cov_g50", "shared_cov_g10",
             "grow_k2", "pr_ce_k1", "pr_ce_k2", "rcr_256"]
# Amendment 5 arms: accepted for team and wiki, left out of `--arms all` for team.
TEAM_EXTRA_ARMS = ["shared_cov_g50", "shared_cov_g10", "grow_k2", "shared_link_g50", "shared_link_g10",
                   "shared_link2_g50", "shared_link2_g10"]
ANALYSIS_PAIRS["team"] += [("pr_ce_k2", "shared_cov_g50"), ("pr_ce_k2", "shared_cov_g10"),
                           ("pr_ce_k2", "grow_k2")]
ANALYSIS_PAIRS["wiki"] = [("pr_ce_k2", "shared_cov_g50"), ("pr_ce_k2", "shared_cov_g10"),
                          ("pr_ce_k2", "grow_k2"), ("pr_ce_k2", "shared_ce_k3"),
                          ("pr_ce_k2", "rcr_256"), ("pr_ce_k2", "pr_ce_k1")]
REFERENCE_ARM = {"indep": "broadcast", "team": "all_docs", "wiki": "all_docs"}


# ================================================================ instances

def _indep_instance(iid, family, question, answer, paragraphs, subs):
    return {"id": iid, "family": family, "setting": "indep", "question": question,
            "answer": answer, "aliases": [], "paragraphs": paragraphs, "subs": subs}


def indep_from_loaded(r):
    """A row from musique_benchmark.load_instances (already in indep form)."""
    return _indep_instance(
        r["id"], r["id"].split("__")[0], r["full_q"], r["full_a"],
        [{"idx": p["idx"], "title": p["title"], "text": p["text"]} for p in r["paragraphs"]],
        [{"q": a["q"], "gold_idx": a["needs"], "answer": a["answer"]} for a in r["agents"]])


def indep_from_train_row(r):
    """Same shape as indep_from_loaded, built from a MuSiQue TRAIN row."""
    indep = [d for d in r["question_decomposition"] if "#" not in d["question"]]
    return _indep_instance(
        r["id"], r["id"].split("__")[0], r["question"], r["answer"],
        [{"idx": p["idx"], "title": p["title"], "text": p["paragraph_text"]}
         for p in r["paragraphs"]],
        [{"q": d["question"], "gold_idx": d["paragraph_support_idx"], "answer": d["answer"]}
         for d in indep])


def _team_instance(r, k):
    inst = to_instance(r, k)
    inst["setting"] = "team"
    return inst


def _pick_team(rows, rng_seed):
    """60 valid chains of each size from a shuffled candidate list (team setting)."""
    cand = [r for r in rows if len(r["question_decomposition"]) in (3, 4)
            and valid_chain(r)]
    random.Random(rng_seed).shuffle(cand)
    picked = {3: [], 4: []}
    for r in cand:
        k = len(r["question_decomposition"])
        if len(picked[k]) < N_PER_SIZE:
            picked[k].append(r)
    chosen = picked[3] + picked[4]
    random.Random(rng_seed).shuffle(chosen)
    return chosen


def used_ids():
    """Ids already consumed by earlier experiments (pipeline chains and the first 250 branching instances)."""
    pipe = sample_instances(40)
    first = load_instances(None)[:250]
    return {p["id"] for p in pipe} | {r["id"] for r in first}


def eval_instances(setting):
    """Validation-split instances for the pre-registered run."""
    if setting == "wiki":
        return wiki2.load()[0]
    used = used_ids()
    indep_rows = [r for r in load_instances(None, offset=250) if r["id"] not in used]
    indep_ids = {r["id"] for r in indep_rows}
    if setting == "indep":
        return [indep_from_loaded(r) for r in indep_rows]
    from datasets import load_dataset
    ds = list(load_dataset("dgslibisey/MuSiQue", split="validation"))
    rows = [r for r in ds if r["id"] not in used and r["id"] not in indep_ids]
    return [_team_instance(r, len(r["question_decomposition"]))
            for r in _pick_team(rows, SEED_ORDER)]


def dev_instances(setting):
    """Train-split instances for smoke tests and tuning (never used for the scorer or mask)."""
    if setting == "wiki":
        return wiki2.load()[1]
    pool = train_partitions()["dev_pool"]
    if setting == "indep":
        rows = [r for r in pool if r["id"].split("__")[0] in BRANCHING
                and sum(1 for d in r["question_decomposition"] if "#" not in d["question"]) >= 2]
        random.Random(SEED_ORDER).shuffle(rows)
        return [indep_from_train_row(r) for r in rows]
    return [_team_instance(r, len(r["question_decomposition"]))
            for r in _pick_team(pool, SEED_ORDER)]


# ============================================================ selection

def deal(inst_id, idxs, k):
    """Random, as-equal-as-possible shards of paragraph idx to k agents (seeded by instance id)."""
    order = sorted(idxs)
    random.Random(inst_id).shuffle(order)
    return [order[j::k] for j in range(k)]


def _shard_of(shards):
    owner = {}
    for s, shard in enumerate(shards):
        for idx in shard:
            owner[idx] = s
    return owner


class CrossEncoderCache:
    """One cross-encoder instance behind a lock, scores cached in memory."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.cache = {}

    def logits(self, q, paras):
        import torch
        with self.lock:
            need = [p for p in paras if (q, _ptext(p)) not in self.cache]
            if need:
                if self.model is None:
                    from sentence_transformers import CrossEncoder
                    self.model = CrossEncoder(CE_MODEL, device="cpu")
                sc = self.model.predict([(q, _ptext(p)) for p in need], batch_size=32,
                                        show_progress_bar=False,
                                        activation_fn=torch.nn.Identity())
                for p, s in zip(need, sc):
                    self.cache[(q, _ptext(p))] = float(s)
            return [self.cache[(q, _ptext(p))] for p in paras]


def _ptext(p):
    return p["title"] + ". " + p["text"]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def shared_top3(inst, ce):
    """One set for all receivers: top 3 by summed sigmoid(CE) over sub-questions with '#j' removed."""
    paras = inst["paragraphs"]
    total = [0.0] * len(paras)
    for s in inst["subs"]:
        if s.get("decide"):
            continue
        q = REF.sub("", s["q"])
        for i, lg in enumerate(ce.logits(q, paras)):
            total[i] += _sigmoid(lg)
    order = sorted(range(len(paras)), key=lambda i: -total[i])
    return [paras[i] for i in order[:3]]


def shared_budget(n, g, k=2):
    """Paragraphs in a shared set for n receivers of k each, repeated copies billed at g."""
    return math.floor(k * n / (1 + (n - 1) * g) + 1e-9)


def shared_cov(inst, ce, arm):
    """One set for all receivers, in a fixed order. Round-robin over the CE rankings of the
    receivers' sub-questions ('#j' removed): rank 1 of each, then rank 2, skipping paragraphs
    already taken, until m are taken. The order taken is the prompt order for every agent."""
    paras = inst["paragraphs"]
    g = int(arm.rsplit("g", 1)[1]) / 100
    recv = [s for s in inst["subs"] if not s.get("decide")]
    m = min(shared_budget(len(recv), g), len(paras))
    ranks = link_ranks(inst, ce, arm.startswith("shared_link_")) if arm.startswith("shared_link") else []
    for s in [] if ranks else recv:
        lg = ce.logits(REF.sub("", s["q"]), paras)
        ranks.append(sorted(range(len(paras)), key=lambda i: -lg[i]))
    taken = []
    for r in range(len(paras)):
        for rk in ranks:
            if len(taken) < m and rk[r] not in taken:
                taken.append(rk[r])
        if len(taken) >= m:
            break
    return [paras[i] for i in taken]


def link_ranks(inst, ce, siblings=True):
    """Rankings for shared_link: a sub-question that refers to '#j' is scored with the text of agent
    j's top paragraph in place of '#j', and paragraphs whose title occurs in that text come first.
    siblings=False (shared_link2, Amendment 8): a paragraph with the parent's own title is not a link."""
    paras = inst["paragraphs"]
    bare = [norm(re.sub(r"\s*\([^)]*\)$", "", p["title"])) for p in paras]
    top, ranks = [], []
    for s in inst["subs"]:
        if s.get("decide"):
            continue
        parents = [top[k - 1] for k in referenced(s["q"])]
        lg = ce.logits(REF.sub(lambda m: _ptext(paras[top[int(m.group(1)) - 1]])[:600], s["q"]), paras)
        text = [f" {norm(paras[p]['text'])} " for p in parents]
        linked = [i not in parents and len(bare[i]) > 3 and any(f" {bare[i]} " in t and (siblings or bare[i] != bare[p])
                                                                  for p, t in zip(parents, text))
                  for i in range(len(paras))]
        rk = sorted(range(len(paras)), key=lambda i: (i in parents, not linked[i], -lg[i]))
        top.append(rk[0])
        ranks.append(rk)
    return ranks


def grow_step(grow, inst, q, ce):
    """grow_k2: append the CE top 2 for the resolved question if not present; return the context."""
    paras = inst["paragraphs"]
    lg = ce.logits(q, paras)
    have = {p["idx"] for p in grow}
    for i in sorted(range(len(paras)), key=lambda i: -lg[i])[:2]:
        if paras[i]["idx"] not in have:
            grow.append(paras[i])
            have.add(paras[i]["idx"])
    return list(grow)


def select(arm, inst, j, q, shards, owner, mask, ce, rcr, shared):
    """Paragraphs agent j sees under arm (before the shuffle). judge_k1 is handled by the runner."""
    paras = inst["paragraphs"]
    by = {p["idx"]: p for p in paras}
    gold = inst["subs"][j]["gold_idx"]
    k_agents = len(inst["subs"])
    own = set(shards[j]) if shards else set()

    if arm in ("all_docs", "full_history", "broadcast"):
        chosen = list(paras)
    elif arm == "none":
        chosen = []
    elif arm == "oracle":
        chosen = [by[gold]]
    elif arm == "edge_oracle":
        keep = {j, owner[gold]}
        chosen = [p for p in paras if owner[p["idx"]] in keep]
    elif arm == "edge_adaptive":
        best, best_s = None, -math.inf
        for s in range(k_agents):
            if s == j:
                continue
            members = [p for p in paras if owner[p["idx"]] == s]
            top = max(ce.logits(q, members)) if members else -math.inf
            if top > best_s:
                best, best_s = s, top
        keep = {j} | ({best} if best is not None else set())
        chosen = [p for p in paras if owner[p["idx"]] in keep]
    elif arm == "edge_static":
        senders = {s for s, r in mask[k_agents] if r == j}
        keep = {j} | senders
        chosen = [p for p in paras if owner[p["idx"]] in keep]
    elif arm == "shared_ce_k3" or arm.startswith(("shared_cov_", "shared_link")):
        chosen = list(shared)
    elif arm.startswith("rcr_"):
        chosen = rcr.select(paras, q, int(arm.split("_")[1]))
    elif arm.startswith("pr_lex_k"):
        k = int(arm.rsplit("k", 1)[1])
        chosen = sorted(paras, key=lambda p: _lexical(p, {"q": q}), reverse=True)[:k]
    elif arm.startswith("pr_ce_k"):
        k = int(arm.rsplit("k", 1)[1])
        lg = ce.logits(q, paras)
        order = sorted(range(len(paras)), key=lambda i: -lg[i])
        chosen = [paras[i] for i in order[:k]]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    chosen = list(chosen)
    if arm.startswith(("shared_cov_", "shared_link")):
        return chosen                   # one fixed order for every agent, not shuffled
    # one random order of all paragraphs per (instance, agent), shared by every arm, so that
    # arms choosing the same set send the same prompt
    order = sorted(p["idx"] for p in paras)
    random.Random(f"{inst['id']}|{j}").shuffle(order)
    rank = {idx: i for i, idx in enumerate(order)}
    return sorted(chosen, key=lambda p: rank[p["idx"]])


JUDGE_TAIL = ("Which single paragraph is most useful for answering the question? "
              "Reply with only its number.")


def build_judge_prompt(q, paras):
    lines = [f"[{i}] [{p['title']}] {p['text']}" for i, p in enumerate(paras, 1)]
    return f"Question: {q}\n\nParagraphs:\n" + "\n\n".join(lines) + "\n\n" + JUDGE_TAIL


def parse_judge(text, n):
    t = text.strip().strip("[]()*.` ").strip()
    m = re.fullmatch(r"(?:paragraph\s*)?#?(\d+)", t, re.IGNORECASE)
    if m is None:                       # otherwise accept a single unambiguous integer
        nums = set(re.findall(r"\d+", text))
        found = int(nums.pop()) if len(nums) == 1 else None
    else:
        found = int(m.group(1))
    return found if found is not None and 1 <= found <= n else None


# ============================================================ edge mask

def learn_mask(path=MASK_PATH):
    """Edge mask from TRAIN mask chains: keep the 50% of directed edges (s -> r) with the highest
    gold-delivery rate, i.e. the fraction of chains where r's gold paragraph lies in shard s.
    Mask keys are team sizes; agents are 0-indexed. Only train chains are read."""
    parts = train_partitions()
    out = {}
    for k in (3, 4):
        chains = parts[f"mask_{k}"]
        hits = collections.Counter()
        for row in chains:
            inst = to_instance_safe(row)
            shards = deal(inst["id"], [p["idx"] for p in inst["paragraphs"]], k)
            owner = _shard_of(shards)
            for r, sub in enumerate(inst["subs"]):
                for s in range(k):
                    if s != r and owner[sub["gold_idx"]] == s:
                        hits[(s, r)] += 1
        n = len(chains)
        edges = [(s, r) for s in range(k) for r in range(k) if s != r]
        rate = {e: hits[e] / n for e in edges}
        n_keep = len(edges) // 2
        keep = sorted(edges, key=lambda e: (-rate[e], e))[:n_keep]
        out[str(k)] = {"keep": [list(e) for e in sorted(keep)],
                       "rate": {f"{s}->{r}": rate[(s, r)] for s, r in edges},
                       "n_chains": n, "convention": "sender s -> receiver r, 0-indexed"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def to_instance_safe(row):
    return to_instance(row, len(row["question_decomposition"]))


def load_mask(path=MASK_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python3 team_benchmark.py --learn-mask")
    raw = json.loads(path.read_text())
    return {int(k): {tuple(e) for e in v["keep"]} for k, v in raw.items()}


# ============================================================ API client

class CallFailed(Exception):
    pass


class QuotaStop(Exception):
    """Stop the whole run cleanly: daily quota exhausted, or HTTP 401/402 (not a row error)."""


class RunStopped(Exception):
    """Another job hit a daily quota; this job is left unrecorded for the rerun."""


class TokenLimiter:
    """Sliding 60 s window on input tokens. Reserve an estimate, then correct it with the reported count."""

    def __init__(self, tpm):
        self.tpm = tpm
        self.win = collections.deque()      # [timestamp, tokens]
        self.cv = threading.Condition()

    def acquire(self, est, stop):
        with self.cv:
            while True:
                if stop.is_set():
                    raise RunStopped()
                now = time.monotonic()
                while self.win and now - self.win[0][0] >= 60:
                    self.win.popleft()
                used = sum(t for _, t in self.win)
                if used + est <= self.tpm or not self.win:
                    entry = [now, est]
                    self.win.append(entry)
                    return entry
                wait = 60 - (now - self.win[0][0]) + 0.05
                self.cv.wait(min(wait, 1.0))

    def correct(self, entry, actual):
        with self.cv:
            entry[1] = actual


def _request(model, prompt, key_gemini, key_openrouter):
    if "/" in model:
        payload = {"model": model, "temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS,
                   "messages": [{"role": "user", "content": prompt}],
                   "usage": {"include": True},
                   "provider": {"order": [OPENROUTER_PINS[model]], "allow_fallbacks": False}}
        if model in REASONING_OFF_MODELS:
            payload["reasoning"] = {"enabled": False}
        headers = {"Authorization": f"Bearer {key_openrouter}",
                   "Content-Type": "application/json"}
        return urllib.request.Request(OPENROUTER_URL, data=json.dumps(payload).encode(),
                                      headers=headers)
    payload = {"contents": [{"parts": [{"text": prompt}]}],
               "generationConfig": {"temperature": 0,
                                    "maxOutputTokens": MAX_OUTPUT_TOKENS}}
    headers = {"x-goog-api-key": key_gemini, "Content-Type": "application/json"}
    return urllib.request.Request(GEMINI_URL.format(model=model),
                                  data=json.dumps(payload).encode(), headers=headers)


def _quota_info(raw):
    """(quotaIds, retry delay in seconds or None) from a Gemini 429 body."""
    try:
        err = json.loads(raw).get("error", {})
    except (ValueError, AttributeError):
        return [], None
    ids, delay = [], None
    for d in err.get("details", []) or []:
        for v in d.get("violations", []) or []:
            ids.append(str(v.get("quotaId", "")))
        if "retryDelay" in d:
            try:
                delay = float(str(d["retryDelay"]).rstrip("s"))
            except ValueError:
                pass
    return ids, delay


def _parse(model, body):
    """Reply text (thought parts excluded) and metadata. An empty reply raises CallFailed,
    with the finish reason and provider in the message so it is visible in the log."""
    if "/" in model:
        choices = body.get("choices") or []
        if not choices:
            raise CallFailed(f"noreply (provider={body.get('provider')})")
        choice = choices[0]
        text = (choice.get("message") or {}).get("content") or ""
        finish = choice.get("finish_reason")
        if finish == "error":
            raise CallFailed(f"finish_reason=error (provider={body.get('provider')})")
        u = body.get("usage") or {}
        meta = {"prompt_tokens": int(u.get("prompt_tokens", 0)),
                "output_tokens": int(u.get("completion_tokens", 0)),
                "thought_tokens": int((u.get("completion_tokens_details") or {})
                                      .get("reasoning_tokens") or 0),
                "cached_tokens": int((u.get("prompt_tokens_details") or {})
                                     .get("cached_tokens") or 0),
                "cost": float(u.get("cost") or 0.0),
                "model_version": body.get("model", model),
                "provider": body.get("provider"), "finish_reason": finish}
    else:
        cands = body.get("candidates") or []
        if not cands:
            block = (body.get("promptFeedback") or {}).get("blockReason", "none")
            raise CallFailed(f"noreply:block={block}")
        cand = cands[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        um = body.get("usageMetadata") or {}
        finish = cand.get("finishReason")
        meta = {"prompt_tokens": int(um.get("promptTokenCount", 0)),
                "output_tokens": int(um.get("candidatesTokenCount", 0)),
                "thought_tokens": int(um.get("thoughtsTokenCount", 0)),
                "cached_tokens": int(um.get("cachedContentTokenCount", 0)),
                "cost": 0.0, "model_version": body.get("modelVersion", model),
                "provider": "google-native", "finish_reason": finish}
    meta["text"] = text
    return meta


def call_model(model, prompt, limiter, stop):
    """One call with rate limiting and retries. Returns a dict; raises CallFailed,
    QuotaStop (daily quota, or HTTP 401/402) or RunStopped."""
    key_g = os.environ.get("GEMINI_API_KEY", "")
    key_o = os.environ.get("OPENROUTER_API_KEY", "")
    est = int(len(prompt) / 3.5) + 16
    attempts = minute_waits = 0
    last = "unknown"
    while True:
        if stop.is_set():
            raise RunStopped()
        entry = limiter.acquire(est, stop)
        req = _request(model, prompt, key_g, key_o)
        delay = None
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = json.loads(r.read())
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (401, 402):
                raise QuotaStop(f"HTTP{code} (authentication or payment): stop the run")
            if code == 429:
                ids, delay = _quota_info(e.read())
                if any("PerDay" in i for i in ids):
                    raise QuotaStop(f"{model}: daily quota exhausted")
                if any("PerMinute" in i for i in ids):
                    minute_waits += 1
                    last = "HTTP429 (per minute)"
                    if minute_waits > MAX_MINUTE_WAITS:
                        raise CallFailed("HTTP429 per-minute budget exhausted")
                    time.sleep((60.0 if delay is None else delay) + random.random())
                    continue
            elif not (code >= 500):
                raise CallFailed(f"HTTP{code}")
            attempts += 1
            last = f"HTTP{code}"
        except (OSError, http.client.HTTPException) as e:
            attempts += 1
            last = type(e).__name__
        except ValueError:
            attempts += 1
            last = "badjson"
        else:
            meta = _parse(model, body)
            limiter.correct(entry, meta["prompt_tokens"])
            return meta
        if attempts >= MAX_ATTEMPTS:
            raise CallFailed(f"retries exhausted ({last})")
        wait = delay if delay is not None else min(2 ** attempts, 60)
        time.sleep(wait * (1 + random.random() * 0.25))


# ============================================================ runner

class Writer:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        torn = False                    # a killed run can leave a half-written last line
        if path.exists() and path.stat().st_size:
            with open(path, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                torn = fh.read(1) != b"\n"
        self.fh = open(path, "a")
        if torn:
            self.fh.write("\n")

    def write(self, rec):
        with self.lock:
            self.fh.write(json.dumps(rec) + "\n")
            self.fh.flush()

    def close(self):
        self.fh.close()


def _now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def _judge(inst, j, q, paras, ce, limiter, stop, model):
    """judge_k1: the model picks one paragraph. Unparsable reply -> CE top-1, flagged."""
    prompt = build_judge_prompt(q, paras)
    resp = call_model(model, prompt, limiter, stop)
    choice = parse_judge(resp["text"], len(paras))
    fallback = choice is None
    if fallback:
        lg = ce.logits(q, paras)
        chosen = paras[max(range(len(paras)), key=lambda i: lg[i])]
    else:
        chosen = paras[choice - 1]
    if resp["finish_reason"] in TRUNCATION_REASONS or not resp["text"].strip():
        print(f"[judge] {inst['id']} agent {j + 1}: finish={resp['finish_reason']} "
              f"empty={not resp['text'].strip()} provider={resp['provider']} "
              f"-> fallback={fallback}", flush=True)
    return chosen, {"judge_prompt_tokens": resp["prompt_tokens"],
                    "judge_output_tokens": resp["output_tokens"],
                    "judge_thought_tokens": resp["thought_tokens"],
                    "judge_cost": resp["cost"], "judge_provider": resp["provider"],
                    "judge_finish_reason": resp["finish_reason"],
                    "judge_choice": choice, "judge_fallback": fallback,
                    "judge_reply": resp["text"][:500]}


def run_job(inst, arm, cfg):
    """One (instance, arm). Team and wiki chains stop at the first failed agent; indep receivers are independent."""
    K = len(inst["subs"])
    team = inst["setting"] in ("team", "wiki")
    wiki = inst["setting"] == "wiki"
    shards = deal(inst["id"], [p["idx"] for p in inst["paragraphs"]], K) \
        if inst["setting"] == "team" else None
    owner = _shard_of(shards) if shards else None
    shared = None
    if arm == "shared_ce_k3":
        shared = shared_top3(inst, cfg["ce"])
    elif arm.startswith(("shared_cov_", "shared_link")):
        shared = shared_cov(inst, cfg["ce"], arm)
    by_idx = {p["idx"]: p for p in inst["paragraphs"]}
    grow = []                                   # grow_k2 context, in order of arrival
    prior = cfg["prior"].get((inst["id"], arm), {})
    answers, transcript = [], []
    n_ok = n_err = 0
    for j in range(K):
        s = inst["subs"][j]
        if (j + 1) in prior:
            r = prior[j + 1]
            answers.append(r["pred"])
            transcript.append({"q": r["q_resolved"], "reply": r["reply"]})
            grow = [by_idx[i] for i in r["delivered"]]   # the state after this agent
            continue
        q = resolve(s["q"], answers)
        judge_fields = {"judge_prompt_tokens": 0, "judge_output_tokens": 0,
                        "judge_thought_tokens": 0, "judge_cost": 0.0,
                        "judge_provider": None, "judge_finish_reason": None,
                        "judge_choice": None, "judge_fallback": False, "judge_reply": None}
        base = {"setting": inst["setting"], "split": cfg["split"], "model": cfg["model"],
                "id": inst["id"], "family": inst["family"], "arm": arm, "agent": j + 1,
                "n_agents": K, "q_raw": s["q"], "q_resolved": q, "gold_idx": s["gold_idx"]}
        try:
            if s.get("decide"):
                paras_sel = []
                msgs = "\n".join(f"{t['q']}: {a}" for t, a in zip(transcript, answers))
            else:
                if arm == "judge_k1":
                    chosen, judge_fields = _judge(inst, j, q, inst["paragraphs"], cfg["ce"],
                                                  cfg["limiter"], cfg["stop"], cfg["model"])
                    paras_sel = [chosen]
                elif arm == "grow_k2":
                    grow = grow_step(grow, inst, q, cfg["ce"])
                    paras_sel = list(grow)
                else:
                    paras_sel = select(arm, inst, j, q, shards, owner, cfg["mask"], cfg["ce"],
                                       cfg["rcr"], shared)
                msgs = messages_for("full_history" if arm == "full_history" else "all_docs_answers",
                                    j, transcript, answers, s["q"])
            prompt = build_prompt(paras_sel, msgs, q)
            resp = call_model(cfg["model"], prompt, cfg["limiter"], cfg["stop"])
            if not resp["text"].strip():
                raise CallFailed(f"empty reply (finish={resp['finish_reason']}, "
                                 f"provider={resp['provider']})")
        except CallFailed as e:
            print(f"[error] {inst['id']} {arm} agent {j + 1}: {e}", flush=True)
            cfg["writer"].write({**base, "error": str(e), "cached_tokens": 0,
                                 "doc_words": 0, "ts": _now()})
            n_err += 1
            if team:
                break
            continue
        text = resp["text"]
        truncated = resp["finish_reason"] in TRUNCATION_REASONS
        if truncated:
            print(f"[truncated] {inst['id']} {arm} agent {j + 1}: finish={resp['finish_reason']} "
                  f"provider={resp['provider']}", flush=True)
        pred = extract(text) or ""
        ids = [p["idx"] for p in paras_sel]
        final = (not team) or j == K - 1
        if wiki:
            correct, gold_answer = wiki2.answer_correct(inst, j, pred), s["answer"]
        elif not final:
            correct, gold_answer = None, None
        elif team:
            gold_answer = inst["answer"]
            correct = any(em(pred, g) for g in [inst["answer"], *inst["aliases"]])
        else:
            gold_answer = s["answer"]
            correct = em(pred, gold_answer)
        row = {**base, "delivered": ids, "n_delivered": len(ids),
               "gold_delivered": s["gold_idx"] in ids,
               "prompt_tokens": resp["prompt_tokens"], "output_tokens": resp["output_tokens"],
               "thought_tokens": resp["thought_tokens"], "cost": resp["cost"],
               "cached_tokens": resp.get("cached_tokens", 0),
               "doc_words": sum(len((p["title"] + " " + p["text"]).split()) for p in paras_sel),
               "provider": resp["provider"], "finish_reason": resp["finish_reason"],
               "truncated": truncated, **judge_fields,
               "reply": text, "pred": pred, "gold_answer": gold_answer,
               "correct": correct, "error": None,
               "model_version": resp["model_version"], "ts": _now()}
        cfg["writer"].write(row)
        n_ok += 1
        answers.append(pred)
        transcript.append({"q": q, "reply": text})
    return n_ok, n_err


def load_rows(path):
    """Latest row per (id, arm, agent); a later success supersedes an earlier error."""
    last = {}
    if path.exists():
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                last[(r["id"], r["arm"], r["agent"])] = r
    return last


def run(args, arms):
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("set OPENROUTER_API_KEY")
    if args.setting == "team" and "edge_static" in arms:
        mask = load_mask()
    else:
        mask = {}
    if args.split == "eval":
        insts = eval_instances(args.setting)
    else:
        insts = dev_instances(args.setting)
    if args.ids:
        insts = [i for i in insts if i["id"] in set(args.ids)]
    if args.limit:
        insts = insts[:args.limit]
    out = pathlib.Path(args.out)
    last = load_rows(out)
    for r in last.values():
        if (r["model"], r["split"], r["setting"]) != (args.model, args.split, args.setting):
            sys.exit(f"{out} holds rows of another model, split or setting; use another --out")
    prior = collections.defaultdict(dict)
    for (iid, arm, agent), r in last.items():
        if r.get("error") is None:
            prior[(iid, arm)][agent] = r
    jobs = []
    for inst in insts:
        for arm in arms:
            need = len(inst["subs"])
            have = prior.get((inst["id"], arm), {})
            if len(have) < need:
                jobs.append((inst, arm))
    print(f"{args.setting}/{args.split}: {len(insts)} instances, {len(arms)} arms; "
          f"{len(jobs)} (instance, arm) jobs to run -> {out}", flush=True)

    ce = CrossEncoderCache()
    rcr = RCRScorer()
    limiter = TokenLimiter(args.tpm)
    stop = threading.Event()
    writer = Writer(out)
    cfg = {"ce": ce, "rcr": rcr, "limiter": limiter, "stop": stop, "writer": writer,
           "mask": mask, "prior": prior, "model": args.model, "split": args.split}

    quota_hit = {"model": None}
    counts = collections.Counter()

    def work(inst, arm):
        if stop.is_set():
            return None
        try:
            return run_job(inst, arm, cfg)
        except QuotaStop as e:
            quota_hit["model"] = str(e)
            stop.set()
            return None
        except RunStopped:
            return None
        except Exception:
            stop.set()
            raise

    try:
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(work, inst, arm): (inst["id"], arm) for inst, arm in jobs}
            n = 0
            for f in as_completed(futs):
                res = f.result()
                n += 1
                iid, arm = futs[f]
                if res is None:
                    continue
                counts["ok"] += res[0]
                counts["err"] += res[1]
                print(f"[{n}/{len(futs)}] {iid} {arm}: {res[0]} ok, {res[1]} errors",
                      flush=True)
    finally:
        writer.close()
    print(f"done: {counts['ok']} agent calls recorded, {counts['err']} errors this run",
          flush=True)
    if quota_hit["model"]:
        print(f"STOPPED: {quota_hit['model']}. Rerun later to resume; completed rows are "
              f"kept and errored rows are retried.", file=sys.stderr, flush=True)
        return 3
    return 0


# ============================================================ analysis

def analyze(args, arms):
    out = pathlib.Path(args.out)
    last = load_rows(out)
    ok = {k: r for k, r in last.items() if r.get("error") is None}
    inst_n = {}
    for (iid, arm, agent), r in last.items():
        inst_n[iid] = r["n_agents"]
    ids = sorted(inst_n)

    def inst_score(iid, arm):
        """Instance score for arm, or None if any agent is missing or failed."""
        K = inst_n[iid]
        if args.setting == "wiki":
            rows = [ok.get((iid, arm, a)) for a in (3, 4)]
            if any(r is None for r in rows):
                return None
            return sum(float(bool(r["correct"])) for r in rows) / 2
        rows = [ok.get((iid, arm, a)) for a in range(1, K + 1)]
        if any(r is None for r in rows):
            return None
        if args.setting == "team":
            return float(bool(rows[-1]["correct"]))
        return sum(float(bool(r["correct"])) for r in rows) / K

    complete_all = [i for i in ids if all(inst_score(i, a) is not None for a in arms)]
    summary = {"setting": args.setting, "split": args.split, "model": args.model,
               "n_instances_recorded": len(ids), "n_complete_all_arms": len(complete_all),
               "arms": {}, "paired": [],
               "bootstrap": {"B": B_RESAMPLES, "seed": 0},
               "permutation": {"B": B_RESAMPLES, "seed": 0,
                               "p_value": "two-sided, sign-flip, add-one corrected"},
               "notes": ("accuracy = final agent (team) or mean receiver correctness "
                         "(indep); errors are excluded, never counted wrong")}
    print(f"{out.name}: setting={args.setting} split={args.split} model={args.model}; "
          f"{len(ids)} instances recorded, {len(complete_all)} complete for all arms\n")
    print(f"{'arm':16s} {'n':>4s} {'err':>4s} {'acc':>7s} {'prompt/inst':>12s} "
          f"{'judge/inst':>10s} {'out/inst':>9s} {'reason/i':>8s} {'cost/inst':>10s} "
          f"{'judgecost':>10s} {'gold_deliv':>10s} {'paras/agt':>9s} {'fallback':>8s} "
          f"{'trunc':>5s}")
    for arm in arms:
        insts_arm = [i for i in ids if inst_score(i, arm) is not None]
        scores = [inst_score(i, arm) for i in insts_arm]
        # rows of instances complete for this arm only, so per-instance means are consistent
        rows_ok = [ok[(i, arm, a)] for i in insts_arm for a in range(1, inst_n[i] + 1)
                   if (i, arm, a) in ok]
        errs = sum(1 for (i, a, _), r in last.items() if a == arm and r.get("error"))
        n_inst = len(scores)
        acc = sum(scores) / n_inst if n_inst else float("nan")
        pt = sum(r["prompt_tokens"] for r in rows_ok) / max(1, len(insts_arm))
        jt = sum(r["judge_prompt_tokens"] + r["judge_output_tokens"] for r in rows_ok) \
            / max(1, len(insts_arm))
        ot = sum(r["output_tokens"] for r in rows_ok) / max(1, len(insts_arm))
        recv = [r for r in rows_ok if args.setting != "wiki" or r["gold_idx"] is not None]
        gd = sum(1 for r in recv if r["gold_delivered"]) / max(1, len(recv))
        cost = sum(r["cost"] + r["judge_cost"] for r in rows_ok) / max(1, len(insts_arm))
        jcost = sum(r["judge_cost"] for r in rows_ok) / max(1, len(insts_arm))
        rsn = sum(r["thought_tokens"] + r["judge_thought_tokens"] for r in rows_ok) \
            / max(1, len(insts_arm))
        trunc = sum(1 for r in rows_ok if r.get("truncated")
                    or r.get("judge_finish_reason") in ("length", "MAX_TOKENS"))
        n_empty_err = sum(1 for (i, a, _), r in last.items()
                          if a == arm and str(r.get("error", "")).startswith("empty"))
        providers = dict(collections.Counter(r.get("provider") for r in rows_ok))
        ppa = sum(r["n_delivered"] for r in recv) / max(1, len(recv))
        fb = sum(1 for r in rows_ok if r["judge_fallback"]) / max(1, len(rows_ok)) \
            if arm == "judge_k1" else None
        summary["arms"][arm] = {"n_instances": n_inst, "errors": errs, "accuracy": acc,
                                "prompt_tokens_per_instance": pt,
                                "judge_tokens_per_instance": jt,
                                "output_tokens_per_instance": ot,
                                "gold_delivery_rate": gd,
                                "paragraphs_per_agent": ppa,
                                "judge_fallback_rate": fb,
                                "cost_per_instance_usd": cost,
                                "judge_cost_per_instance_usd": jcost,
                                "reasoning_tokens_per_instance": rsn,
                                "truncated_replies": trunc,
                                "empty_reply_errors": n_empty_err,
                                "providers": providers}
        fbs = f"{fb:8.3f}" if fb is not None else f"{'-':>8s}"
        print(f"{arm:16s} {n_inst:4d} {errs:4d} {acc:7.3f} {pt:12.0f} {jt:10.0f} "
              f"{ot:9.0f} {rsn:8.0f} {cost:10.5f} {jcost:10.5f} {gd:10.3f} {ppa:9.2f} "
              f"{fbs} {trunc:5d}")

    def paired(A, B):
        both = [i for i in ids if inst_score(i, A) is not None and inst_score(i, B) is not None]
        d = [inst_score(i, A) - inst_score(i, B) for i in both]
        if not d:
            return None
        mean = sum(d) / len(d)
        lo, hi = bootstrap_ci(d)
        p = sign_flip_p(d)
        rec = {"A": A, "B": B, "n_pairs": len(d), "n_dropped": len(ids) - len(d), "diff": mean, "ci95": [lo, hi], "p": p,
               "A_only": sum(1 for x in d if x > 0), "B_only": sum(1 for x in d if x < 0)}
        summary["paired"].append(rec)
        return rec

    ref = REFERENCE_ARM[args.setting]
    pairs = [(a, ref) for a in arms if a != ref] + ANALYSIS_PAIRS[args.setting]
    print(f"\npaired differences (A - B), instances complete for both arms;"
          f" bootstrap B={B_RESAMPLES}, sign-flip B={B_RESAMPLES}; no multiplicity correction")
    print(f"{'A':16s} {'B':16s} {'n':>4s} {'diff':>7s} {'95% CI':>18s} {'p':>7s} "
          f"{'A>B':>4s} {'B>A':>4s}")
    seen = set()
    for A, B in pairs:
        if (A, B) in seen or A not in arms or B not in arms:
            continue
        seen.add((A, B))
        rec = paired(A, B)
        if rec is None:
            print(f"{A:16s} {B:16s}  no complete instances")
            continue
        print(f"{A:16s} {B:16s} {rec['n_pairs']:4d} {rec['diff']:+7.3f} "
              f"[{rec['ci95'][0]:+.3f},{rec['ci95'][1]:+.3f}] {rec['p']:7.4f} "
              f"{rec['A_only']:4d} {rec['B_only']:4d}")

    summary_path = pathlib.Path(args.summary) if args.summary else \
        RESULTS / f"summary_{out.stem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nsummary -> {summary_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=["indep", "team", "wiki"], default="team")
    ap.add_argument("--split", choices=["eval", "dev"], default="dev")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--arms", nargs="+", default=["all"],
                    help="arm names, or 'all' for every arm of the setting")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="+", default=None, help="run only these instances")
    ap.add_argument("--tpm", type=int, default=14000,
                    help="input tokens per minute (free tier is 16000)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--learn-mask", action="store_true",
                    help="learn the edge_static mask from TRAIN mask chains (no API calls)")
    args = ap.parse_args()

    if args.model not in OPENROUTER_PINS:
        ap.error(f"model {args.model!r} has no provider pin; add it to OPENROUTER_PINS "
                 f"(allowed: {sorted(OPENROUTER_PINS)})")
    if args.learn_mask:
        out = learn_mask()
        for k, v in out.items():
            print(f"team size {k}: keep {v['keep']} from {v['n_chains']} chains")
        print(f"mask -> {MASK_PATH}")
        return 0

    all_arms = {"indep": INDEP_ARMS, "team": TEAM_ARMS, "wiki": WIKI_ARMS}[args.setting]
    valid = all_arms + (TEAM_EXTRA_ARMS if args.setting in ("team", "wiki") else [])
    arms = all_arms if args.arms == ["all"] else args.arms
    bad = [a for a in arms if a not in valid]
    if bad:
        ap.error(f"arms {bad} not in the {args.setting} setting")
    if not args.out:
        safe = args.model.replace("/", "-")
        args.out = str(RESULTS / f"{args.split}_{args.setting}_{safe}.jsonl")
    if args.analyze:
        analyze(args, arms)
        return 0
    return run(args, arms)


if __name__ == "__main__":
    sys.exit(main())
