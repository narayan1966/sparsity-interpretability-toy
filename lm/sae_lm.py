"""Sparse autoencoders on the activations of the small language models, for the sparsity-vs-readability paper.

For every checkpoint we train top-k sparse autoencoders (SAEs) at two sites in every layer
  resid   residual stream after the block            (width d = 256)
  mlp     post-GELU feed-forward hidden units        (width 4d = 1024; the "neurons" of analyze_clean.py)
All SAEs of one checkpoint train together on the same stream of training text. Every SAE has the same
dictionary expansion and the same k (active latents per token), so reconstruction quality and L0 are
matched across arms and the comparison is about what the latents look like, not how many fire.

Measures on the fixed validation text of analyze_clean.py (128 sequences of 256 tokens), per SAE:
  fvu            fraction of variance unexplained
  loss_rec       fraction of the loss gap between mean-ablating the site and the clean model that is
                 recovered when the site is replaced by its SAE reconstruction (1 = lossless)
  dead           fraction of latents that fire on fewer than --live-min validation tokens
  act_pr         participation ratio of a latent's mean activation over the 100 most frequent current
                 tokens (the same "activation spread" as in the paper's Table X); lower = fires for fewer token types
  top1           share of that mean activation vector held by its largest token class; higher = more single-token
  abl_pr         participation ratio of the rise in loss per next-token class when the latent is removed from the
                 reconstruction (the paper's "ablation spread"), over a random sample of live latents
  abl_cls        number of next-token classes hurt by more than --class-eps nats
For the mlp site we also report the same act_pr / top1 for the raw neurons ("neuron" rows), so every
latent number has a neuron number next to it.

    python sae_lm.py --data data/tinystories --ckpts "runs/*.pt" --out sae_runs.json
    python sae_lm.py --data data/tinystories --ckpts runs_smoke/tiny_dense_s0.pt --steps 40 --batch 4 --ablate 8 --train-file val.bin   (smoke test)
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_clean import class_ids, eval_tokens, load, pr


# ----------------------------------------------------------------------------- SAE
class TopKSAE(nn.Module):
    def __init__(self, d_in, n_lat, k):
        super().__init__()
        self.k = k
        self.W_dec = nn.Parameter(F.normalize(torch.randn(n_lat, d_in), dim=1))
        self.W_enc = nn.Parameter(self.W_dec.data.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_lat))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        v, i = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, i, F.relu(v))

    def decode(self, z):
        return z @ self.W_dec + self.b_dec

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def renorm(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)


# ----------------------------------------------------------------------------- hooks
class Sites:
    """Capture, or replace, the activation at every (layer, site)."""

    def __init__(self, model):
        self.model, self.cap, self.rep, self.hs = model, {}, {}, []
        for li, blk in enumerate(model.blocks):
            self.hs.append(blk.register_forward_hook(self._resid(li)))
            self.hs.append(blk.fc2.register_forward_pre_hook(self._mlp(li)))

    def _resid(self, li):
        def f(m, a, out):
            self.cap[(li, "resid")] = out
            r = self.rep.get((li, "resid"))
            return r(out) if r is not None else None
        return f

    def _mlp(self, li):
        def f(m, args):
            h = args[0]
            self.cap[(li, "mlp")] = h
            r = self.rep.get((li, "mlp"))
            return (r(h),) if r is not None else None
        return f


def train_tokens(path, n_seq, seq, rng):
    d = np.memmap(path, dtype=np.uint16, mode="r")
    ix = rng.integers(0, len(d) - seq - 1, n_seq)
    return torch.from_numpy(d[ix[:, None] + np.arange(seq)].astype(np.int64))


# ----------------------------------------------------------------------------- one checkpoint
def run_ckpt(path, inp, tgt, a, dev):
    model, cfg = load(path, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    S = Sites(model)
    d, L = cfg["d"], cfg["layers"]
    width = {"resid": d, "mlp": 4 * d}
    keys = [(li, s) for li in range(L) for s in ("resid", "mlp")]
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    tpath = Path(a.data) / a.train_file

    # activation scale (mean norm -> sqrt(width)) and mean, from a few batches
    with torch.no_grad():
        acc = {k: [] for k in keys}
        for _ in range(4):
            model(train_tokens(tpath, a.batch, a.seq, rng).to(dev))
            for k in keys:
                acc[k].append(S.cap[k].reshape(-1, width[k[1]]).float())
    mu, sc = {}, {}
    for k in keys:
        x = torch.cat(acc[k])
        mu[k] = x.mean(0)
        sc[k] = float((x - mu[k]).norm(dim=1).mean() / width[k[1]] ** 0.5)
    del acc

    saes = {k: TopKSAE(width[k[1]], a.expand * width[k[1]], a.k).to(dev) for k in keys}
    for k in keys:
        saes[k].b_dec.data = (mu[k] / sc[k]).clone()
    opt = torch.optim.Adam([p for s in saes.values() for p in s.parameters()], lr=a.lr, betas=(0.9, 0.999))
    fired = {k: torch.zeros(a.expand * width[k[1]], device=dev) for k in keys}
    t0, last = time.time(), {}
    for step in range(a.steps):
        lr = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.no_grad():
            model(train_tokens(tpath, a.batch, a.seq, rng).to(dev))
            xs = {k: ((S.cap[k].reshape(-1, width[k[1]]).float() - mu[k]) / sc[k] + mu[k] / sc[k]) for k in keys}
        loss = 0
        for k in keys:
            rec, z = saes[k](xs[k])
            err = (rec - xs[k]).pow(2).sum(-1).mean()
            loss = loss + err / xs[k].pow(2).sum(-1).mean()
            fired[k] += (z > 0).float().sum(0)
            last[k] = (xs[k].detach(), (rec - xs[k]).detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for s in saes.values():
            s.renorm()
        # revive latents that have not fired for a while, aimed at poorly reconstructed inputs
        if step in a.revive_at:
            nrev = 0
            for k in keys:
                dead = (fired[k] == 0).nonzero().view(-1)
                if len(dead):
                    x, e = last[k]
                    top = e.pow(2).sum(-1).topk(min(len(dead), len(e))).indices
                    dead = dead[: len(top)]
                    v = F.normalize(e[top], dim=1)
                    saes[k].W_dec.data[dead] = v
                    saes[k].W_enc.data[:, dead] = v.t() * 0.2
                    saes[k].b_enc.data[dead] = 0
                    for p, ax in ((saes[k].W_dec, 0), (saes[k].W_enc, 1), (saes[k].b_enc, 0)):
                        st = opt.state.get(p)
                        if st:
                            for nm in ("exp_avg", "exp_avg_sq"):
                                st[nm].index_fill_(ax, dead, 0.0)
                    nrev += len(dead)
                fired[k].zero_()
            print(f"    step {step}: revived {nrev} dead latents", flush=True)
        if step % 500 == 0 or step == a.steps - 1:
            print(f"    step {step:5d}  mean rel. error {float(loss) / len(keys):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    return evaluate(model, S, saes, mu, sc, keys, width, inp, tgt, a, dev), cfg


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, S, saes, mu, sc, keys, width, inp, tgt, a, dev):
    K = a.top
    lut = class_ids(tgt, K)
    cls_t, cls_i = lut[tgt].view(-1), lut[inp.clamp(max=len(lut) - 1)].view(-1)
    cnt_t = torch.bincount(cls_t, minlength=K + 1)[:K].clamp_min(1).float()
    cnt_i = torch.bincount(cls_i, minlength=K + 1)[:K].clamp_min(1).float()

    def ce(per_token=False):
        lg = model(inp)
        l = F.cross_entropy(lg.float().view(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
        return l if per_token else l.mean()

    S.rep = {}
    base_l = ce(True)
    base = float(base_l.mean())
    clean = {k: S.cap[k].reshape(-1, width[k[1]]).float().clone() for k in keys}
    out = []
    for k in keys:
        li, site = k
        sae, w = saes[k], width[k[1]]
        x = (clean[k] - mu[k]) / sc[k] + mu[k] / sc[k]
        rec, z = sae(x)
        fvu = float((rec - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())
        shape = S.cap[k].shape

        def splice(r):
            return lambda h: (((r - mu[k] / sc[k]) * sc[k]) + mu[k]).view(shape).to(h.dtype)

        S.rep = {k: splice(rec)}
        ce_rec = float(ce())
        S.rep = {k: (lambda h, m=mu[k]: m.expand(h.numel() // w, w).reshape(h.shape).to(h.dtype))}
        ce_mean = float(ce())
        S.rep = {}
        n_fire = (z > 0).sum(0)
        live = n_fire >= a.live_min

        def spreads(act):
            per = torch.zeros(K + 1, act.shape[1], device=dev).index_add_(0, cls_i, act)[:K] / cnt_i[:, None]
            return pr(per.t()), per.max(0).values / per.sum(0).clamp_min(1e-30)

        act_pr, top1 = spreads(z)
        row = {"layer": li, "site": site, "kind": "sae", "latents": int(z.shape[1]),
               "fvu": fvu, "loss_clean": base, "loss_rec": ce_rec, "loss_mean_abl": ce_mean,
               "loss_recovered": (ce_mean - ce_rec) / max(ce_mean - base, 1e-9),
               "dead_frac": float(1 - live.float().mean()), "l0": float((z > 0).sum(-1).float().mean()),
               "act_pr_median": float(act_pr[live].median()) if live.any() else None,
               "top1_median": float(top1[live].median()) if live.any() else None}
        # ablation spread over a random sample of live latents
        js = live.nonzero().view(-1)
        if len(js) and a.ablate > 0:
            g = torch.Generator().manual_seed(0)
            js = js[torch.randperm(len(js), generator=g)[: a.ablate].to(dev)]
            for _ in [0]:
                S.rep = {k: splice(rec)}
                b_cls = torch.zeros(K + 1, device=dev).index_add_(0, cls_t, ce(True))[:K] / cnt_t
            d_all, d_pr, d_n = [], [], []
            for j in js.tolist():
                zz = z.clone(); zz[:, j] = 0
                S.rep = {k: splice(sae.decode(zz))}
                l = ce(True)
                per = torch.zeros(K + 1, device=dev).index_add_(0, cls_t, l)[:K] / cnt_t
                dc = (per - b_cls).clamp_min(0)
                d_all.append(float(l.mean()) - ce_rec); d_pr.append(float(pr(dc))); d_n.append(int((dc > a.class_eps).sum()))
            S.rep = {}
            d_all, d_pr, d_n = (torch.tensor(v) for v in (d_all, d_pr, d_n))
            lv = d_all > a.live_eps
            row.update({"abl_live_frac": float(lv.float().mean()), "abl_n": len(js),
                        "abl_pr_median": float(d_pr[lv].median()) if lv.any() else None,
                        "abl_classes_median": float(d_n[lv].float().median()) if lv.any() else None})
        out.append(row)
        if site == "mlp":  # the raw neurons, measured the same way
            h = F.relu(clean[k])
            nl = (h > 0).sum(0) >= a.live_min
            npr, nt1 = spreads(h)
            out.append({"layer": li, "site": site, "kind": "neuron", "latents": int(h.shape[1]),
                        "dead_frac": float(1 - nl.float().mean()),
                        "act_pr_median": float(npr[nl].median()) if nl.any() else None,
                        "top1_median": float(nt1[nl].median()) if nl.any() else None})
    return out


def summarize(rows):
    """Mean over layers of every numeric field, per (site, kind)."""
    res = {}
    for site in ("resid", "mlp"):
        for kind in ("sae", "neuron"):
            r = [x for x in rows if x["site"] == site and x["kind"] == kind]
            if not r:
                continue
            res[f"{site}/{kind}"] = {f: float(np.mean([x[f] for x in r if x.get(f) is not None]))
                                     for f in r[0] if f not in ("layer", "site", "kind") and any(x.get(f) is not None for x in r)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", default="sae_runs.json")
    ap.add_argument("--train-file", default="train.bin", help="token file in --data to train the SAEs on")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16, help="sequences per step")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--expand", type=int, default=8, help="dictionary size = expand * width")
    ap.add_argument("--k", type=int, default=16, help="active latents per token")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--revive-at", type=int, nargs="*", default=None)
    ap.add_argument("--ablate", type=int, default=128, help="latents per SAE to ablate (0 = skip)")
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--eval-seq", type=int, default=256)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--live-min", type=int, default=10, help="validation tokens a latent must fire on to count as live")
    ap.add_argument("--live-eps", type=float, default=1e-4)
    ap.add_argument("--class-eps", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.revive_at is None:
        a.revive_at = [int(a.steps * f) for f in (0.15, 0.3, 0.45, 0.6)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    inp, tgt = eval_tokens(a.data, a.n_seq, a.eval_seq, dev)
    paths = sorted(p for pat in a.ckpts for p in glob.glob(pat))
    done = {r["ckpt"]: r for r in json.load(open(a.out))} if Path(a.out).exists() else {}
    res = list(done.values())
    for p in paths:
        if p in done:
            print(f"{Path(p).stem}: already done, skipping")
            continue
        t = time.time()
        print(f"{Path(p).stem}", flush=True)
        rows, cfg = run_ckpt(p, inp, tgt, a, dev)
        s = summarize(rows)
        res.append({"ckpt": str(p), "args": vars(a), "rows": rows, "summary": s})
        json.dump(res, open(a.out, "w"), indent=1)
        for key, v in s.items():
            print(f"  {key:12s} " + "  ".join(f"{f}={v[f]:.3f}" for f in ("fvu", "loss_recovered", "dead_frac", "act_pr_median", "top1_median", "abl_pr_median", "abl_classes_median") if f in v), flush=True)
        print(f"  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
