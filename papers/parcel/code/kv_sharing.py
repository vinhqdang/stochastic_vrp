"""Sharing attention key-value pairs instead of text (reimplemented from the KVComm paper,
arXiv 2510.03346, Section 3 and Appendix B; not the authors' code). Runs on one GPU.

The sender reads a context; the receiver reads only its question and attends, in the selected
layers, to the sender's key-value pairs. Layer score: mean attention from question tokens to
context tokens on calibration inputs (alpha = 1, the paper's setting for Llama models), without
the beginning-of-sequence token, which absorbs attention whatever the content (Amendment 4); the top
ceil(r*L) layers are shared. Non-selected layers are masked, which is equivalent to not sending
them. Both agents are the same model, as in the paper's same-model pairs.

  python kv_sharing.py payload.json out.jsonl dev|eval
"""
import json
import math
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

NAME = "unsloth/Llama-3.2-3B-Instruct"
MAX_NEW, N_CALIB = 160, 8


class KV:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(NAME)
        self.m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16, device_map="cuda",
                                                      attn_implementation="eager").eval()
        self.L = self.m.config.num_hidden_layers
        self.off, self.n_ctx = set(), 0
        for l, layer in enumerate(self.m.model.layers):
            layer.self_attn.register_forward_pre_hook(self.hook(l), with_kwargs=True)
        c = self.m.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.bytes_per_token_layer = 2 * c.num_key_value_heads * hd * 2      # keys and values, fp16
        eos = self.m.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def hook(self, l):
        def f(mod, args, kw):
            if l in self.off and self.n_ctx:
                a = kw["attention_mask"].clone()
                a[..., :self.n_ctx] = False if a.dtype == torch.bool else torch.finfo(a.dtype).min
                kw["attention_mask"] = a
            return args, kw
        return f

    def chat(self, user):
        s = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, date_string="26 Jul 2024")
        return self.tok(s, return_tensors="pt", add_special_tokens=False).input_ids.cuda()

    def mask(self, q, past):
        dt = self.m.dtype
        a = torch.full((q, past + q), torch.finfo(dt).min, dtype=dt, device="cuda")
        return torch.triu(a, diagonal=past + 1)[None, None]

    def step(self, ids, cache, past, pos0, attn=False):
        q = ids.shape[1]
        return self.m(ids, past_key_values=cache, attention_mask=self.mask(q, past),
                      position_ids=torch.arange(pos0, pos0 + q, device="cuda")[None],
                      use_cache=True, output_attentions=attn,
                      **({} if attn else {"logits_to_keep": 1}))

    @torch.no_grad()
    def send(self, context):
        ids = self.tok(context, return_tensors="pt").input_ids.cuda()
        self.off, self.n_ctx = set(), 0
        cache = DynamicCache()
        self.step(ids, cache, 0, 0)
        return cache, ids.shape[1]

    @torch.no_grad()
    def run(self, user, context=None, layers=None, offset=True):
        cache, c = (DynamicCache(), 0) if context is None else self.send(context)
        self.off = set() if layers is None else set(range(self.L)) - set(layers)
        self.n_ctx = c
        ids = self.chat(user)
        torch.cuda.synchronize()
        t0 = time.time()
        pos, past, out, first = (c if offset else 0), c, [], None
        cur = ids
        for _ in range(MAX_NEW):
            o = self.step(cur, cache, past, pos)
            past, pos = past + cur.shape[1], pos + cur.shape[1]
            cur = o.logits[:, -1:].argmax(-1)
            t = int(cur)
            first = first or time.time() - t0
            if t in self.eos:
                break
            out.append(t)
        return {"reply": self.tok.decode(out, skip_special_tokens=True), "context_tokens": c,
                "receiver_tokens": ids.shape[1], "first_token_s": round(first, 4)}

    @torch.no_grad()
    def layer_scores(self, rows):
        tot = torch.zeros(self.L)
        for r in rows:
            cache, c = self.send(r["contexts"]["all"])
            o = self.step(self.chat(r["question"]), cache, c, c, attn=True)
            tot += torch.stack([a[0, :, :, 1:c].float().sum(-1).mean().cpu() for a in o.attentions])
        s = tot / len(rows)
        return ((s - s.min()) / (s.max() - s.min())).tolist()


def main(payload, out, split):
    data = json.load(open(payload))
    kv = KV()
    scores = kv.layer_scores(data["dev"][:N_CALIB])
    order = sorted(range(kv.L), key=lambda l: -scores[l])
    top = {r: sorted(order[:math.ceil(r * kv.L)]) for r in (0.3, 0.5, 0.7, 1.0)}
    print("layers", {r: v for r, v in top.items()}, "bytes/token/layer", kv.bytes_per_token_layer, flush=True)
    text = lambda a: (lambda r: kv.run(r["contexts"][a] + "\n\n" + r["question"]))
    share = lambda a, r_, o=True: (lambda r: kv.run(r["question"], r["contexts"][a], top[r_], o))
    if split == "dev":
        rows = data["dev"][N_CALIB:]
        arms = {"text_all": text("all"), "text_oracle": text("oracle"),
                "kv_all_1.0": share("all", 1.0), "kv_all_1.0_nooffset": share("all", 1.0, False),
                "kv_all_0.7": share("all", .7), "kv_all_0.7_nooffset": share("all", .7, False)}
    else:
        rows = data["eval"]
        off = os.environ.get("KV_OFFSET", "1") == "1"
        arms = {"none": lambda r: kv.run("(no documents provided)\n\n" + r["question"]),
                "text_all": text("all"), "text_oracle": text("oracle")}
        arms |= {f"text_{a}": text(a) for a in ("pr_ce_k2", "shared_ce_k3")}
        arms |= {f"kv_all_{r}": share("all", r, off) for r in (.3, .5, .7)}
        arms |= {f"kv_pr_ce_k2_{r}": share("pr_ce_k2", r, off) for r in (.5, .7)}
    done = {(x["id"], x["agent"], x["arm"]) for x in map(json.loads, open(out))} if os.path.exists(out) else set()
    t0 = time.time()
    with open(out, "a") as fh:
        for n, r in enumerate(rows):
            for a, f in arms.items():
                if (r["id"], r["agent"], a) in done:
                    continue
                x = f(r)
                nl = len(top[float(a.split("_")[-1] if "nooffset" not in a else a.split("_")[-2])]) if a.startswith("kv") else 0
                x["kv_bytes"] = nl * kv.bytes_per_token_layer * x["context_tokens"]
                fh.write(json.dumps({"id": r["id"], "agent": r["agent"], "arm": a, "gold": r["answer"], **x}) + "\n")
            fh.flush()
            if n % 10 == 0:
                print(n + 1, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
