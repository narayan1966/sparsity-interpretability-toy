"""Faster sae_lm.py. Same measures, same command line, same JSON layout (plus a few timing fields).

What changed, and why the results are the same quantities as before:

Training
  * Sparse decode. A top-k latent vector has only k non-zero entries, so the reconstruction is built from
    the k selected rows of W_dec (F.embedding_bag) instead of a dense (tokens x latents) @ W_dec matmul.
    This is the same function; it removes about half of the matmul work and the dense latent tensor.
  * TF32 matmuls while training (RTX cards; --no-tf32 turns this off). Evaluation always runs in full fp32.
  * The frozen language model is run only up to the last block (the output head, which is not used
    for training the SAEs, is skipped).
  * Fused Adam, one subtraction instead of two for the reconstruction error, "fired" counted from the
    selected indices instead of a dense (latents) reduction over a dense latent tensor.

Evaluation
  * Ablating one latent only changes the reconstruction at the tokens where that latent fires, and (the model
    is causal and every sequence is independent) only the sequences that contain such a token can change loss.
    So the ablated latent is removed with a rank-one update (rec - v * W_dec[j]) and the language model is run
    only on the affected sequences, with many latents batched in one forward pass. The loss change is then
    exactly (ablated loss - baseline loss) summed over those sequences, which is the same number the full
    run gives, because every other sequence is unchanged.
  * Latent activation spread and top-1 share use the sparse (index, value) form directly.

    python sae_lm_fast.py --data data/tinystories --ckpts "runs/*.pt" --out sae_runs.json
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

    def encode_topk(self, x):
        """(values after ReLU, indices), each (tokens, k)."""
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        v, i = pre.topk(self.k, dim=-1, sorted=False)
        return F.relu(v), i

    def decode_sparse(self, v, i):
        return F.embedding_bag(i, self.W_dec, per_sample_weights=v, mode="sum") + self.b_dec

    def forward(self, x):
        v, i = self.encode_topk(x)
        return self.decode_sparse(v, i), v, i

    @torch.no_grad()
    def renorm(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)


# ----------------------------------------------------------------------------- hooks
class Sites:
    """Capture, or replace, the activation at every (layer, site)."""

    def __init__(self, model):
        self.model, self.cap, self.rep, self.hs = model, {}, {}, []
        self.off = 0  # index of the first sequence of the chunk being run (set by ce_tokens)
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


@torch.no_grad()
def trunk(model, idx):
    """The blocks only: enough to fire every hook, without the (unused) output head."""
    x = model.tok(idx) + model.pos(torch.arange(idx.shape[1], device=idx.device))
    for blk in model.blocks:
        x = blk(x)
    return x


def train_tokens(path, n_seq, seq, rng):
    d = np.memmap(path, dtype=np.uint16, mode="r")
    ix = rng.integers(0, len(d) - seq - 1, n_seq)
    return torch.from_numpy(d[ix[:, None] + np.arange(seq)].astype(np.int64))


def set_tf32(on):
    torch.set_float32_matmul_precision("high" if on else "highest")


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def rows(S, full, h, T):
    """The rows of a (sequences*T, width) replacement that belong to the chunk currently being run."""
    return full[S.off * T:(S.off + h.shape[0]) * T].view(h.shape).to(h.dtype)


@torch.no_grad()
def ce_tokens(model, S, inp, tgt, chunk=32, collect=None):
    """Per-token cross-entropy (n_seq, T), computed a few sequences at a time so the (tokens x vocab) logits stay small."""
    out = []
    for s in range(0, inp.shape[0], chunk):
        S.off = s
        lg = model(inp[s:s + chunk])
        if collect is not None:
            for k, v in S.cap.items():
                collect.setdefault(k, []).append(v.reshape(-1, v.shape[-1]).float().clone())
        out.append(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), tgt[s:s + chunk].reshape(-1),
                                   reduction="none").view(lg.shape[0], -1))
    return torch.cat(out)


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
    set_tf32(a.tf32 and dev == "cuda")

    # activation scale (mean norm -> sqrt(width)) and mean, from a few batches
    with torch.no_grad():
        acc = {k: [] for k in keys}
        for _ in range(4):
            trunk(model, train_tokens(tpath, a.batch, a.seq, rng).to(dev))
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
    opt = torch.optim.Adam([p for s in saes.values() for p in s.parameters()], lr=a.lr, betas=(0.9, 0.999),
                           fused=(dev == "cuda"))
    fired = {k: torch.zeros(a.expand * width[k[1]], device=dev) for k in keys}
    sync(dev)
    t0, last = time.time(), {}
    for step in range(a.steps):
        lr = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.no_grad():
            trunk(model, train_tokens(tpath, a.batch, a.seq, rng).to(dev))
            xs = {k: S.cap[k].reshape(-1, width[k[1]]).float() / sc[k] for k in keys}
        loss = 0
        for k in keys:
            rec, v, i = saes[k](xs[k])
            diff = rec - xs[k]
            loss = loss + diff.pow(2).sum(-1).mean() / xs[k].pow(2).sum(-1).mean()
            fired[k].index_add_(0, i.reshape(-1), (v > 0).reshape(-1).float())
            last[k] = (xs[k].detach(), diff.detach())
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
                    vv = F.normalize(e[top], dim=1)
                    saes[k].W_dec.data[dead] = vv
                    saes[k].W_enc.data[:, dead] = vv.t() * 0.2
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
            print(f"    step {step:5d}  mean rel. error {float(loss.detach()) / len(keys):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    sync(dev)
    t_train = time.time() - t0

    set_tf32(a.eval_tf32 and dev == "cuda")
    t1 = time.time()
    rows = evaluate(model, S, saes, mu, sc, keys, width, inp, tgt, a, dev)
    sync(dev)
    return rows, cfg, {"train_seconds": t_train, "eval_seconds": time.time() - t1}


# ----------------------------------------------------------------------------- evaluation
def ablation_stats(model, S, key, sae, v, i, rec, js, base_l, inp, tgt, cls_t3, cnt_t, scale, K, a, dev):
    """Rise in loss when one latent is removed, for the latents js: total, participation ratio over
    next-token classes, and number of classes hurt. Exact: only sequences where the latent fires are re-run.

    base_l is the per-token loss with the SAE reconstruction spliced in (n_seq*T,)."""
    n_seq, T = inp.shape
    N = n_seq * T
    n_lat, w = sae.W_dec.shape
    base3 = base_l.view(n_seq, T)

    # (latent, token, coefficient) for every non-zero activation of the sampled latents, grouped by latent
    sel = torch.full((n_lat,), -1, dtype=torch.long, device=dev)
    sel[js] = torch.arange(len(js), device=dev)
    tok_idx, slot = (v > 0).nonzero(as_tuple=True)
    lat = i[tok_idx, slot]
    loc = sel[lat]
    keep = loc >= 0
    tok_idx, slot, loc = tok_idx[keep], slot[keep], loc[keep]
    coef = v[tok_idx, slot]
    order = torch.argsort(loc, stable=True)
    tok_idx, loc, coef = tok_idx[order], loc[order], coef[order]
    seq_idx = tok_idx // T
    pair_key = torch.unique(loc * n_seq + seq_idx)                 # sorted (latent, sequence) pairs
    pairs_per = torch.bincount(pair_key // n_seq, minlength=len(js)).cpu().tolist()
    ent_per = torch.bincount(loc, minlength=len(js)).cpu()
    ent_start = torch.cat([torch.zeros(1, dtype=torch.long), ent_per.cumsum(0)]).tolist()

    d_all = torch.zeros(len(js), device=dev)
    d_pr = torch.zeros(len(js), device=dev)
    d_n = torch.zeros(len(js), device=dev)
    # greedy chunks of latents so one forward pass sees about abl_batch (latent, sequence) pairs
    chunks, cur, cnt = [], [], 0
    for j, c in enumerate(pairs_per):
        cur.append(j)
        cnt += c
        if cnt >= a.abl_batch:
            chunks.append(cur)
            cur, cnt = [], 0
    if cur:
        chunks.append(cur)

    pk_cpu = (pair_key // n_seq).cpu()
    pk_start = torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(pk_cpu, minlength=len(js)).cumsum(0)]).tolist()

    with torch.no_grad():
        rec3 = rec.view(n_seq, T, w)
        for ch in chunks:
            lo, hi = ent_start[ch[0]], ent_start[ch[-1] + 1]
            e_tok, e_loc, e_coef = tok_idx[lo:hi], loc[lo:hi], coef[lo:hi]
            plo, phi = pk_start[ch[0]], pk_start[ch[-1] + 1]
            keys_ch = pair_key[plo:phi]                                  # sorted
            p_loc, p_seq = keys_ch // n_seq, keys_ch % n_seq
            e_key = e_loc * n_seq + e_tok // T
            pidx = torch.searchsorted(keys_ch, e_key)
            dec_rows = sae.W_dec[js[e_loc]]                              # (entries, w)
            R = rec3[p_seq].clone()                                      # (pairs, T, w)
            R.index_put_((pidx, e_tok % T), -e_coef[:, None] * dec_rows, accumulate=True)
            n_pairs = len(keys_ch)
            delta = torch.zeros(n_pairs, T, device=dev)
            for s in range(0, n_pairs, a.abl_batch):
                e = min(s + a.abl_batch, n_pairs)
                Rs = (R[s:e] * scale).reshape(-1, w)
                S.rep = {key: (lambda h, Rs=Rs: rows(S, Rs, h, T))}
                delta[s:e] = ce_tokens(model, S, inp[p_seq[s:e]], tgt[p_seq[s:e]], chunk=a.abl_batch) - base3[p_seq[s:e]]
            S.rep = {}
            m = len(ch)
            lat_local = p_loc - ch[0]
            d_all[ch] = torch.zeros(m, device=dev).index_add_(0, lat_local, delta.sum(1)) / N
            cls_pairs = cls_t3[p_seq]                                    # (pairs, T)
            acc = torch.zeros(m * (K + 1), device=dev).index_add_(
                0, (lat_local[:, None] * (K + 1) + cls_pairs).reshape(-1), delta.reshape(-1)).view(m, K + 1)[:, :K]
            dc = (acc / cnt_t).clamp_min(0)
            d_pr[ch] = pr(dc)
            d_n[ch] = (dc > a.class_eps).sum(1).float()
    return d_all, d_pr, d_n


@torch.no_grad()
def evaluate(model, S, saes, mu, sc, keys, width, inp, tgt, a, dev):
    K = a.top
    n_seq, T = inp.shape
    lut = class_ids(tgt, K)
    cls_t, cls_i = lut[tgt].view(-1), lut[inp.clamp(max=len(lut) - 1)].view(-1)
    cls_t3 = cls_t.view(n_seq, T)
    cnt_t = torch.bincount(cls_t, minlength=K + 1)[:K].clamp_min(1).float()
    cnt_i = torch.bincount(cls_i, minlength=K + 1)[:K].clamp_min(1).float()

    def ce(per_token=False):
        l = ce_tokens(model, S, inp, tgt).reshape(-1)
        return l if per_token else l.mean()

    def dense_spreads(act):
        per = torch.zeros(K + 1, act.shape[1], device=dev).index_add_(0, cls_i, act)[:K] / cnt_i[:, None]
        return pr(per.t()), per.max(0).values / per.sum(0).clamp_min(1e-30)

    def sparse_spreads(v, i, n_lat):
        flat = (cls_i[:, None] * n_lat + i).reshape(-1)
        per = torch.zeros((K + 1) * n_lat, device=dev).index_add_(0, flat, v.reshape(-1)).view(K + 1, n_lat)[:K]
        per = per / cnt_i[:, None]
        return pr(per.t()), per.max(0).values / per.sum(0).clamp_min(1e-30)

    S.rep = {}
    got = {}
    base = float(ce_tokens(model, S, inp, tgt, collect=got).mean())
    clean = {k: torch.cat(got[k]) for k in keys}
    del got
    out = []
    for k in keys:
        li, site = k
        sae, w = saes[k], width[k[1]]
        n_lat = sae.W_dec.shape[0]
        x = clean[k] / sc[k]
        v, i = sae.encode_topk(x)
        rec = sae.decode_sparse(v, i)
        fvu = float((rec - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())
        def splice(r):
            full = r * sc[k]
            return lambda h: rows(S, full, h, T)

        S.rep = {k: splice(rec)}
        base_l = ce(True)
        ce_rec = float(base_l.mean())
        S.rep = {k: (lambda h, m=mu[k]: m.expand(h.numel() // w, w).reshape(h.shape).to(h.dtype))}
        ce_mean = float(ce())
        S.rep = {}
        n_fire = torch.bincount(i[v > 0], minlength=n_lat)
        live = n_fire >= a.live_min
        act_pr, top1 = sparse_spreads(v, i, n_lat)
        row = {"layer": li, "site": site, "kind": "sae", "latents": int(n_lat),
               "fvu": fvu, "loss_clean": base, "loss_rec": ce_rec, "loss_mean_abl": ce_mean,
               "loss_recovered": (ce_mean - ce_rec) / max(ce_mean - base, 1e-9),
               "dead_frac": float(1 - live.float().mean()), "l0": float((v > 0).sum(-1).float().mean()),
               "act_pr_median": float(act_pr[live].median()) if live.any() else None,
               "top1_median": float(top1[live].median()) if live.any() else None}
        # ablation spread over a random sample of live latents (same sample as sae_lm.py)
        js = live.nonzero().view(-1)
        if len(js) and a.ablate > 0:
            g = torch.Generator().manual_seed(0)
            js = js[torch.randperm(len(js), generator=g)[: a.ablate].to(dev)]
            d_all, d_pr, d_n = ablation_stats(model, S, k, sae, v, i, rec, js, base_l, inp, tgt, cls_t3, cnt_t,
                                              sc[k], K, a, dev)
            lv = d_all > a.live_eps
            row.update({"abl_live_frac": float(lv.float().mean()), "abl_n": len(js),
                        "abl_pr_median": float(d_pr[lv].median()) if lv.any() else None,
                        "abl_classes_median": float(d_n[lv].median()) if lv.any() else None})
        out.append(row)
        if site == "mlp":  # the raw neurons, measured the same way
            h = F.relu(clean[k])
            nl = (h > 0).sum(0) >= a.live_min
            npr, nt1 = dense_spreads(h)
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
    ap.add_argument("--abl-batch", type=int, default=32, help="(latent, sequence) pairs per forward pass in the ablation")
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--eval-seq", type=int, default=256)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--live-min", type=int, default=10, help="validation tokens a latent must fire on to count as live")
    ap.add_argument("--live-eps", type=float, default=1e-4)
    ap.add_argument("--class-eps", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tf32", dest="tf32", action="store_false", help="train in full fp32 (slower)")
    ap.add_argument("--eval-tf32", action="store_true", help="also use TF32 in the evaluation (not recommended)")
    ap.set_defaults(tf32=True)
    a = ap.parse_args()
    if a.revive_at is None:
        a.revive_at = [int(a.steps * f) for f in (0.15, 0.3, 0.45, 0.6)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_tf32(False)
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
        rows, cfg, timing = run_ckpt(p, inp, tgt, a, dev)
        s = summarize(rows)
        res.append({"ckpt": str(p), "args": vars(a), "rows": rows, "summary": s, "timing": timing})
        json.dump(res, open(a.out, "w"), indent=1)
        for key, v in s.items():
            print(f"  {key:12s} " + "  ".join(f"{f}={v[f]:.3f}" for f in ("fvu", "loss_recovered", "dead_frac", "act_pr_median", "top1_median", "abl_pr_median", "abl_classes_median") if f in v), flush=True)
        print(f"  ({time.time() - t:.0f}s: train {timing['train_seconds']:.0f}s, evaluation {timing['eval_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
