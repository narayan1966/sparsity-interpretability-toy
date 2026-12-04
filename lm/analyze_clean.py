"""Neuron cleanliness of trained checkpoints, the language-model analogue of the toy-model measure.

For every MLP neuron (post-GELU unit) we measure two things on a fixed set of validation text.

  ablation spread   zero the neuron, see how much the loss rises on each of the K most frequent
                    next tokens, and take the participation ratio of those rises. This is the
                    effective number of token classes the neuron matters for. Lower is cleaner.
  activation spread participation ratio of the neuron's mean activation over the K most frequent
                    current tokens. Lower means it fires for fewer kinds of input.

Neurons whose removal changes the loss by less than --live-eps are counted as inactive and left
out of the spread statistics.

    python analyze_clean.py --data data/tinystories --ckpts "runs_long/*.pt" --out clean_long.json
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_lm import GPT


def pr(x, dim=-1):
    """Participation ratio (sum x)^2 / sum x^2 along dim, 0 where x is all zero."""
    s1, s2 = x.sum(dim), (x * x).sum(dim)
    return torch.where(s2 > 0, s1 * s1 / s2.clamp_min(1e-30), torch.zeros_like(s1))


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    c = ck["config"]
    m = GPT(c["vocab"], c["d"], c["layers"], c["heads"], c["seq"]).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), c


def eval_tokens(data, n_seq, seq, dev):
    d = np.memmap(Path(data) / "val.bin", dtype=np.uint16, mode="r")
    ix = np.random.default_rng(4321).integers(0, len(d) - seq - 1, n_seq)
    x = torch.from_numpy(d[ix[:, None] + np.arange(seq + 1)].astype(np.int64)).to(dev)
    return x[:, :-1].contiguous(), x[:, 1:].contiguous()


def class_ids(tokens, top):
    """Map token ids to 0..K-1 for the K most frequent ids in the sample, K for everything else."""
    ids, counts = torch.unique(tokens, return_counts=True)
    keep = ids[counts.argsort(descending=True)[:top]]
    lut = torch.full((int(ids.max()) + 1,), top, dtype=torch.long, device=tokens.device)
    lut[keep] = torch.arange(len(keep), device=tokens.device)
    return lut


def analyze(path, inp, tgt, a, dev):
    model, cfg = load(path, dev)
    K = a.top
    lut = class_ids(tgt, K)
    cls_t, cls_i = lut[tgt].view(-1), lut[inp.clamp(max=len(lut) - 1)].view(-1)
    cnt_t = torch.bincount(cls_t, minlength=K + 1)[:K].clamp_min(1).float()
    cnt_i = torch.bincount(cls_i, minlength=K + 1)[:K].clamp_min(1).float()
    state = {"layer": None, "j": None, "cap": None}

    def pre(mod, args):
        h = args[0]
        if state["cap"] is not None:
            state["cap"].append(h.detach())
        if state["j"] is not None:
            h = h.clone()
            h[..., state["j"]] = 0
            return (h,)

    for blk in model.blocks:
        blk.fc2.register_forward_pre_hook(pre)

    @torch.no_grad()
    def losses():
        lg = model(inp)
        l = F.cross_entropy(lg.float().view(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
        per = torch.zeros(K + 1, device=dev).index_add_(0, cls_t, l)[:K] / cnt_t
        return per, l.mean()

    base_cls, base_all = losses()
    layers = []
    for li, blk in enumerate(model.blocks):
        n = blk.fc1.weight.shape[0]
        js = torch.arange(n) if a.neurons >= n else torch.randperm(n, generator=torch.Generator().manual_seed(0))[: a.neurons]
        # activation spread, one pass
        state["cap"] = []
        with torch.no_grad():
            model(inp)
        act = F.relu(state["cap"][li].reshape(-1, n))
        state["cap"] = None
        per_cls = torch.zeros(K + 1, n, device=dev).index_add_(0, cls_i, act)[:K] / cnt_i[:, None]
        act_pr = pr(per_cls.t())[js.to(dev)]
        act_live = (act.mean(0) > a.live_eps)[js.to(dev)]
        # ablation spread, one pass per neuron
        d_all, d_pr, d_n = [], [], []
        for j in js.tolist():
            state["j"] = j
            per, tot = losses()
            dc = (per - base_cls).clamp_min(0)
            d_all.append(float(tot - base_all))
            d_pr.append(float(pr(dc)))
            d_n.append(int((dc > a.class_eps).sum()))
        state["j"] = None
        d_all, d_pr, d_n = map(lambda v: torch.tensor(v, device=dev), (d_all, d_pr, d_n))
        live = d_all > a.live_eps
        layers.append({
            "layer": li, "neurons": len(js), "live_frac": float(live.float().mean()),
            "abl_pr_median": float(d_pr[live].median()) if live.any() else None,
            "abl_pr_mean": float(d_pr[live].mean()) if live.any() else None,
            "abl_classes_median": float(d_n[live].float().median()) if live.any() else None,
            "abl_importance_weighted_pr": float((d_pr[live] * d_all[live]).sum() / d_all[live].sum()) if live.any() else None,
            "act_live_frac": float(act_live.float().mean()),
            "act_pr_median": float(act_pr[act_live].median()) if act_live.any() else None,
        })
    ok = [l for l in layers if l["abl_pr_median"] is not None]
    avg = lambda k: float(np.mean([l[k] for l in ok])) if ok else None
    return {"ckpt": str(path), "eval_loss": float(base_all), "layers": layers,
            "live_frac": avg("live_frac"), "abl_pr_median": avg("abl_pr_median"),
            "abl_classes_median": avg("abl_classes_median"),
            "abl_importance_weighted_pr": avg("abl_importance_weighted_pr"),
            "act_pr_median": avg("act_pr_median")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", default="clean.json")
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--top", type=int, default=100, help="number of token classes")
    ap.add_argument("--neurons", type=int, default=10**9, help="neurons per layer to ablate (all by default)")
    ap.add_argument("--live-eps", type=float, default=1e-4, help="loss rise (nats) below which a neuron counts as inactive")
    ap.add_argument("--class-eps", type=float, default=0.01, help="loss rise (nats) for a class to count as affected")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    inp, tgt = eval_tokens(a.data, a.n_seq, a.seq, dev)
    paths = sorted(p for pat in a.ckpts for p in glob.glob(pat))
    res = []
    for p in paths:
        t = time.time()
        r = analyze(p, inp, tgt, a, dev)
        res.append(r)
        print(f"{Path(p).stem:42s} loss {r['eval_loss']:.3f}  live {r['live_frac']:.2f}  "
              f"ablation PR {r['abl_pr_median']:.2f}  classes>{a.class_eps:g} {r['abl_classes_median']:.1f}  "
              f"act PR {r['act_pr_median']:.2f}  ({time.time() - t:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
