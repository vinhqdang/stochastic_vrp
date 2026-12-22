"""RCR-Router reimplementation (arXiv 2508.04903v5) as a relevance baseline.

No public code was found for RCR-Router, so this follows the paper's
description and departs from it in three places (reported in the paper):

  * the importance scorer uses frozen all-MiniLM-L6-v2 embeddings instead
    of text-embedding-3-small;
  * the learned budget allocator is replaced by a fixed budget per arm
    (512 and 256 tokens; the pool is about 2,600 tokens, so 512 is the
    only budget where the paper's allocator would be non-trivial);
  * there is no iterative memory update.

Components
----------
rcr_select      Algorithm 1 (selector), a pure function, unit-tested.
RCRMLP          small MLP on [q*d, |q-d|, cos(q,d)] -> logit.
train_scorer    trains the MLP on MuSiQue TRAIN sub-questions only and
                writes results/rcr_scorer.pt plus results/rcr_scorer.json
                (top-1 / top-3 recall on 300 other TRAIN instances).
RCRScorer       loads the weights; .select(paras, question, budget) runs
                the scorer and Algorithm 1.
train_partitions  deterministic split of MuSiQue TRAIN into scorer
                training, scorer check, edge-mask chains, and the dev pool
                used by --split dev. The validation split is never read here.

USAGE
  python3 rcr_baseline.py --train     # ~10 min on 4 CPU cores (embedding dominates)
"""

import argparse
import json
import math
import pathlib
import random
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))

from musique_benchmark import BRANCHING, _lexical, tokens_of  # noqa: E402
from pipeline_agents import REF, referenced  # noqa: E402

ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WEIGHTS = RESULTS / "rcr_scorer.pt"
SIDECAR = RESULTS / "rcr_scorer.json"
BUDGETS = (256, 512)

PART_SEED = 0
N_TRAIN = 3000          # scorer training instances (MuSiQue train)
N_CHECK = 300           # held-out train instances for the recall report
N_MASK_PER_SIZE = 250   # edge-mask chains per team size (3 and 4 sub-questions)
HIDDEN = 256
EPOCHS = 10             # fixed in advance; no early stopping, no tuning
BATCH = 256
LR = 5e-4
WEIGHT_DECAY = 1e-4
WARMUP_FRAC = 0.1
TORCH_SEED = 0
TZ = timezone(timedelta(hours=7))   # times are recorded in GMT+7


# ------------------------------------------------------------ data helpers

def valid_chain(row):
    """True when every '#k' in sub-question j refers to k <= j (as to_instance)."""
    qd = row["question_decomposition"]
    if not qd:
        return False
    for j, d in enumerate(qd):
        if d.get("paragraph_support_idx") is None:
            return False
        for ref in referenced(d["question"]):
            if not 1 <= ref <= j:
                return False
    return True


def norm_par(p):
    """Train-split paragraph (paragraph_text) -> the {idx,title,text} shape used everywhere."""
    return {"idx": p["idx"], "title": p["title"], "text": p["paragraph_text"]}


def ptext(p):
    return p["title"] + ". " + p["text"]


def resolved_subqs(row):
    """(resolved question, gold paragraph idx) per sub-question of a TRAIN row.

    '#k' is replaced by the GOLD answer of sub-question k (training
    setting). Sub-questions with an invalid back-reference are skipped.
    """
    qd = row["question_decomposition"]
    answers = [d.get("answer") for d in qd]
    out = []
    for j, d in enumerate(qd):
        refs = referenced(d["question"])
        if any(not 1 <= k <= j or answers[k - 1] is None for k in refs):
            continue
        if d.get("paragraph_support_idx") is None:
            continue
        q = REF.sub(lambda m: str(answers[int(m.group(1)) - 1]), d["question"])
        out.append((q, d["paragraph_support_idx"]))
    return out


def train_partitions(seed=PART_SEED):
    """Deterministic, disjoint partition of MuSiQue TRAIN.

    scorer_train   first N_TRAIN rows of the shuffle
    scorer_check   next N_CHECK rows (recall report only)
    mask_3, mask_4 N_MASK_PER_SIZE valid chains of each size (edge-mask learning)
    dev_pool       everything else; the only pool --split dev draws from
    """
    from datasets import load_dataset
    rows = list(load_dataset("dgslibisey/MuSiQue", split="train"))
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    shuffled = [rows[i] for i in order]
    scorer_train = shuffled[:N_TRAIN]
    scorer_check = shuffled[N_TRAIN:N_TRAIN + N_CHECK]
    rest = shuffled[N_TRAIN + N_CHECK:]
    mask = {3: [], 4: []}
    dev_pool = []
    for r in rest:
        k = len(r["question_decomposition"])
        if k in mask and len(mask[k]) < N_MASK_PER_SIZE and valid_chain(r):
            mask[k].append(r)
        else:
            dev_pool.append(r)
    return {"scorer_train": scorer_train, "scorer_check": scorer_check,
            "mask_3": mask[3], "mask_4": mask[4], "dev_pool": dev_pool}


# ---------------------------------------------------------------- selector

def rcr_select(items, budget):
    """Algorithm 1 of RCR-Router.

    items: dicts with "score" in (0,1) and "length" in tokens.
    1. drop items longer than the budget;
    2. sort by score/length (descending, stable);
    3. add each item that still fits;
    4. return whichever is better by total score: that set, or the single
       best-scoring feasible item.
    Ties go to the greedy set.
    """
    feas = [it for it in items if it["length"] <= budget]
    if not feas:
        return []
    order = sorted(feas, key=lambda it: it["score"] / it["length"], reverse=True)
    greedy, used = [], 0
    for it in order:
        if used + it["length"] <= budget:
            greedy.append(it)
            used += it["length"]
    best_single = max(feas, key=lambda it: it["score"])
    if best_single["score"] > sum(it["score"] for it in greedy):
        return [best_single]
    return greedy


# ------------------------------------------------------------------ model

def _torch():
    import torch
    return torch


def make_mlp(d=384, hidden=HIDDEN):
    torch = _torch()
    nn = torch.nn

    class RCRMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2 * d + 1, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

        def forward(self, q, p):
            cos = (q * p).sum(-1, keepdim=True)
            x = torch.cat([q * p, (q - p).abs(), cos], dim=-1)
            return self.net(x).squeeze(-1)
    return RCRMLP()


class _Embedder:
    """One shared SentenceTransformer behind a lock, with an in-memory cache."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.cache = {}

    def _load(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(ST_MODEL, device="cpu")

    def embed(self, texts):
        torch = _torch()
        with self.lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
            if missing:
                self._load()
                vecs = self.model.encode(missing, batch_size=64,
                                         convert_to_tensor=True,
                                         normalize_embeddings=True,
                                         show_progress_bar=False)
                for t, v in zip(missing, vecs):
                    self.cache[t] = v.detach().cpu()
            return torch.stack([self.cache[t] for t in texts])


class RCRScorer:
    """Trained importance scorer. Thread-safe; scores are sigmoid(logit) in (0,1)."""

    def __init__(self, path=WEIGHTS):
        torch = _torch()
        if not pathlib.Path(path).exists():
            raise FileNotFoundError(f"{path} missing; run: python3 rcr_baseline.py --train")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model = make_mlp(ckpt["config"]["dim"], ckpt["config"]["hidden"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.emb = _Embedder()

    def scores(self, question, paras):
        torch = _torch()
        q = self.emb.embed([question])
        p = self.emb.embed([ptext(x) for x in paras])
        with torch.no_grad():
            logits = self.model(q.expand_as(p), p)
        return [float(torch.sigmoid(x)) for x in logits]

    def select(self, paras, question, budget):
        """Algorithm 1 over the paragraphs; returns the chosen paragraph dicts."""
        if not paras:
            return []
        scores = self.scores(question, paras)
        items = [{"para": p, "score": s, "length": tokens_of(p)}
                 for p, s in zip(paras, scores)]
        return [it["para"] for it in rcr_select(items, budget)]


# --------------------------------------------------------------- training

def _build(rows):
    """Unique paragraph texts, questions, and (q, p, label) index triples."""
    ptexts, pidx = [], {}
    questions, qpairs = [], []
    for row in rows:
        pars = [norm_par(p) for p in row["paragraphs"]]
        texts = [ptext(p) for p in pars]
        for t in texts:
            if t not in pidx:
                pidx[t] = len(ptexts)
                ptexts.append(t)
        for q, gold in resolved_subqs(row):
            qi = len(questions)
            questions.append(q)
            for p, t in zip(pars, texts):
                qpairs.append((qi, pidx[t], 1.0 if p["idx"] == gold else 0.0))
    return ptexts, questions, qpairs


def train_scorer(epochs=EPOCHS):
    torch = _torch()
    torch.manual_seed(TORCH_SEED)
    parts = train_partitions()  # validation split is never read
    train_rows, check_rows = parts["scorer_train"], parts["scorer_check"]
    emb = _Embedder()
    emb._load()

    t0 = time.time()
    ptexts, questions, qpairs = _build(train_rows)
    print(f"train: {len(train_rows)} instances, {len(questions)} sub-questions, "
          f"{len(ptexts)} unique paragraphs, {len(qpairs)} pairs "
          f"({sum(1 for x in qpairs if x[2])} positive)", flush=True)
    P = emb.embed(ptexts)
    Q = emb.embed(questions)
    print(f"embedded in {time.time() - t0:.0f}s", flush=True)

    qi = torch.tensor([x[0] for x in qpairs])
    pi = torch.tensor([x[1] for x in qpairs])
    y = torch.tensor([x[2] for x in qpairs])
    model = make_mlp()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(qpairs)
    steps_per_epoch = math.ceil(n / BATCH)
    total = epochs * steps_per_epoch
    warm = max(1, int(WARMUP_FRAC * total))

    def lr_mult(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(TORCH_SEED)

    t1 = time.time()
    last_loss = float("nan")
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for s in range(0, n, BATCH):
            b = perm[s:s + BATCH]
            logits = model(Q[qi[b]], P[pi[b]])
            loss = loss_fn(logits, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
        last_loss = tot / n
        print(f"epoch {ep + 1}/{epochs} loss {last_loss:.4f} "
              f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t1:.0f}s)",
              flush=True)
    model.eval()

    # Recall on the 300 held-out TRAIN instances (no tuning from this).
    emb_cache = emb
    hits = {"rcr": {1: [], 3: []}, "lexical": {1: [], 3: []}}
    n_rec = 0
    for row in check_rows:
        pars = [norm_par(p) for p in row["paragraphs"]]
        for q, gold in resolved_subqs(row):
            n_rec += 1
            qv = emb_cache.embed([q])
            pv = emb_cache.embed([ptext(p) for p in pars])
            with torch.no_grad():
                sc = model(qv.expand_as(pv), pv).tolist()
            order = sorted(range(len(pars)), key=lambda i: -sc[i])
            lex = sorted(range(len(pars)),
                         key=lambda i: -_lexical(pars[i], {"q": q}))
            for k in (1, 3):
                hits["rcr"][k].append(float(gold in [pars[i]["idx"] for i in order[:k]]))
                hits["lexical"][k].append(float(gold in [pars[i]["idx"] for i in lex[:k]]))

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")
    rec = {k: {"top1": avg(v[1]), "top3": avg(v[3])} for k, v in hits.items()}

    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"dim": 384, "hidden": HIDDEN}}, WEIGHTS)
    sidecar = {
        "scorer": "RCR-style MLP on frozen all-MiniLM-L6-v2 embeddings",
        "embedding_model": ST_MODEL,
        "features": "[q*d, |q-d|, cos(q,d)] -> MLP(hidden=%d) -> sigmoid" % HIDDEN,
        "train_split": "MuSiQue train (validation split not used)",
        "train_partition_seed": PART_SEED,
        "n_train_instances": len(train_rows),
        "n_train_subquestions": len(questions),
        "n_train_pairs": n,
        "n_train_positives": int(y.sum().item()),
        "n_check_instances": len(check_rows),
        "n_check_receivers": n_rec,
        "recall_check_instances": {
            "rcr_top1": rec["rcr"]["top1"], "rcr_top3": rec["rcr"]["top3"],
            "lexical_top1": rec["lexical"]["top1"],
            "lexical_top3": rec["lexical"]["top3"]},
        "epochs": epochs, "batch_size": BATCH, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "warmup_frac": WARMUP_FRAC,
        "lr_schedule": "linear warm-up then cosine to 0",
        "loss": "BCE with logits (positive = supporting paragraph)",
        "torch_seed": TORCH_SEED, "final_train_loss": last_loss,
        "train_seconds": round(time.time() - t0, 1),
        "trained_at": datetime.now(TZ).isoformat(timespec="seconds"),
    }
    SIDECAR.write_text(json.dumps(sidecar, indent=2))
    print(json.dumps(sidecar["recall_check_instances"], indent=2), flush=True)
    print(f"weights -> {WEIGHTS}\nsidecar -> {SIDECAR}", flush=True)
    return sidecar


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true",
                    help="train the importance scorer and write weights + sidecar")
    args = ap.parse_args()
    if not args.train:
        ap.error("nothing to do: pass --train")
    train_scorer()


if __name__ == "__main__":
    main()
