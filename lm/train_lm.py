"""Train a small GPT from scratch with dense or sparse weights.

Arms
  dense   no mask
  static  random mask at init, fixed
  gse     random mask at init, then Guided Stochastic Exploration until --anneal of training
  prune   dense until --prune-at, then per-matrix magnitude pruning, then fine-tune

Sparse targets (--target, comma separated): mlp, attn (q, k, v, proj), emb (tied token embedding).
Every matrix is ranked and kept at --density on its own. Same seed gives the same model
init and the same data order in every arm, so runs can be compared pairwise.

    python train_lm.py --data data/tinystories --size tiny --arm dense
    python train_lm.py --data data/tinystories --size tiny --arm gse --target mlp --density 0.25
    python train_lm.py --data data/tinystories --size nano --arm gse --steps 60 --seq 64 --batch 8   (smoke test)
"""
import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"nano": (64, 2, 2), "tiny": (256, 4, 4), "small": (384, 6, 6), "medium": (512, 8, 8)}  # d, layers, heads


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, d, layers, heads, seq):
        super().__init__()
        self.d = d
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "fc2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * layers))

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


# ----------------------------------------------------------------------------- data
class Loader:
    """Random windows from a uint16 token file, built in a background thread."""

    def __init__(self, path, batch, seq, seed, device, depth=4):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.batch, self.seq, self.device = batch, seq, device
        self.rng = np.random.default_rng(seed)
        self.off = np.arange(seq + 1)
        self.q = queue.Queue(depth)
        threading.Thread(target=self._fill, daemon=True).start()

    def _fill(self):
        pin = self.device == "cuda"
        while True:
            ix = self.rng.integers(0, len(self.data) - self.seq - 1, self.batch)
            t = torch.from_numpy(self.data[ix[:, None] + self.off].astype(np.int64))
            self.q.put(t.pin_memory() if pin else t)

    def next(self):
        return self.q.get().to(self.device, non_blocking=True)


def fixed_val_batches(path, n, batch, seq, device):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(1234)  # same windows in every run
    ix = rng.integers(0, len(data) - seq - 1, (n, batch))
    off = np.arange(seq + 1)
    return torch.from_numpy(data[ix[..., None] + off].astype(np.int64)).to(device)


# ----------------------------------------------------------------------------- sparsity
def build_groups(model, targets):
    """(name, parameter, row slice). q, k, v are separate groups of the fused qkv weight."""
    d, G = model.d, []
    for i, b in enumerate(model.blocks):
        if "attn" in targets:
            G += [(f"b{i}.{n}", b.qkv.weight, slice(j * d, (j + 1) * d)) for j, n in enumerate("qkv")]
            G.append((f"b{i}.proj", b.proj.weight, slice(None)))
        if "mlp" in targets:
            G += [(f"b{i}.fc1", b.fc1.weight, slice(None)), (f"b{i}.fc2", b.fc2.weight, slice(None))]
    if "emb" in targets:
        G.append(("tok", model.tok.weight, slice(None)))
    return G


class Sparse:
    def __init__(self, groups, density, device, seed):
        self.groups, self.density, self.active = groups, density, False
        self.params = list({id(p): p for _, p, _ in groups}.values())
        self.M = {p: torch.ones_like(p) for p in self.params}  # float 0/1, one per parameter
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.device, self.swaps = device, 0

    def view(self, p, sl):
        return self.M[p][sl].view(-1)

    def keep(self, n):
        return int(round(self.density * n))

    def random_init(self):
        for _, p, sl in self.groups:
            m = self.view(p, sl)
            idx = torch.rand(m.numel(), generator=self.gen, device=self.device).topk(self.keep(m.numel())).indices
            m.zero_()
            m[idx] = 1
            p.data[sl].mul_(self.M[p][sl])
        self.active = True

    def mask_grads(self):
        torch._foreach_mul_([p.grad for p in self.params], [self.M[p] for p in self.params])

    @staticmethod
    def reset_moments(opt, p, sl, idx):
        s = opt.state.get(p)
        if s:
            for k in ("exp_avg", "exp_avg_sq"):
                s[k][sl].view(-1)[idx] = 0

    @torch.no_grad()
    def gse_update(self, alpha, gamma, opt):
        for _, p, sl in self.groups:
            m, w, g = self.view(p, sl), p.data[sl].view(-1), p.grad[sl].reshape(-1)
            act = m > 0
            n_act = int(act.sum())
            k = int(round(alpha * n_act))
            if k == 0:
                continue
            ncand = min(max(int(gamma * n_act), k), m.numel() - n_act)
            r = torch.rand(m.numel(), generator=self.gen, device=self.device)
            r[act] = 2.0
            cand = r.topk(ncand, largest=False).indices  # random inactive subset
            grow = cand[g[cand].abs().topk(k).indices]  # dense gradient picks the grown ones
            a = w.abs()
            a[~act] = float("inf")
            prune = a.topk(k, largest=False).indices  # smallest active weights; never a just-grown one
            m[prune] = 0
            w[prune] = 0
            m[grow] = 1  # new weights start at zero
            idx = torch.cat([prune, grow])
            self.reset_moments(opt, p, sl, idx)
            self.swaps += k

    @torch.no_grad()
    def magnitude_prune(self, opt):
        for _, p, sl in self.groups:
            m, w = self.view(p, sl), p.data[sl].view(-1)
            keep = w.abs().topk(self.keep(m.numel())).indices
            new = torch.zeros_like(m)
            new[keep] = 1
            gone = ((m > 0) & (new == 0)).nonzero().flatten()
            m.copy_(new)
            w.mul_(new)
            self.reset_moments(opt, p, sl, gone)
        self.active = True

    def stats(self):
        n = sum(self.view(p, sl).numel() for _, p, sl in self.groups)
        act = sum(int((self.view(p, sl) > 0).sum()) for _, p, sl in self.groups)
        nz = sum(int((p.data[sl] != 0).sum()) for _, p, sl in self.groups)
        return {"target_params": n, "target_active": act, "target_nonzero": nz}

    def check(self):
        for name, p, sl in self.groups:
            m = self.view(p, sl)
            assert int((m > 0).sum()) == self.keep(m.numel()), f"{name}: active count drifted"
            assert float((p.data[sl].view(-1) * (m == 0)).abs().max()) == 0.0, f"{name}: weight outside mask"


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, batches, n, device):
    model.eval()
    tot = torch.zeros((), device=device)
    for x in batches[:n]:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x[:, :-1])
        tot += F.cross_entropy(logits.float().view(-1, logits.size(-1)), x[:, 1:].reshape(-1))
    model.train()
    return float(tot / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--size", default="tiny", choices=SIZES)
    ap.add_argument("--arm", default="dense", choices=["dense", "static", "gse", "prune"])
    ap.add_argument("--target", default="mlp", help="comma list of mlp, attn, emb")
    ap.add_argument("--density", type=float, default=0.25, help="fraction of weights kept in each targeted matrix")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dT", type=int, default=100, help="GSE update interval in steps")
    ap.add_argument("--alpha0", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=1.0, help="GSE candidate set size as a multiple of active count")
    ap.add_argument("--anneal", type=float, default=0.6, help="GSE topology frozen after this fraction of steps")
    ap.add_argument("--prune-at", type=float, default=0.8, help="prune arm: fraction of steps trained dense")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--final-batches", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    targets = set(a.target.split(",")) if a.arm != "dense" else set()
    assert targets <= {"mlp", "attn", "emb"}, "target must be a subset of mlp,attn,emb"
    tag = "dense" if a.arm == "dense" else f"{a.arm}_{'+'.join(sorted(targets))}_d{a.density:g}"
    name = f"{a.size}_{tag}_s{a.seed}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.json").exists() and not a.force:
        print(f"skip {name} (already done)")
        return

    data = Path(a.data)
    meta = json.load(open(data / "meta.json"))
    d, L, H = SIZES[a.size]
    torch.manual_seed(a.seed)
    model = GPT(meta["vocab_size"], d, L, H, a.seq).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev == "cuda")
    sp = Sparse(build_groups(model, targets), a.density, dev, a.seed) if targets else None
    if sp and a.arm in ("static", "gse"):
        sp.random_init()

    train = Loader(data / "train.bin", a.batch, a.seq, a.seed, dev)
    val = fixed_val_batches(data / "val.bin", a.final_batches, a.batch, a.seq, dev)
    T = a.steps
    warm = max(1, int(0.02 * T))
    anneal_end, prune_step = int(a.anneal * T), int(a.prune_at * T)

    def lr_at(t):
        if t < warm:
            return a.lr * (t + 1) / warm
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, T - warm))))

    print(f"{name}: {n_params / 1e6:.2f}M params, device={dev}, tokens/step={a.batch * a.seq * a.accum}")
    curve, tr_curve = [], []
    run_loss, run_n = torch.zeros((), device=dev), 0
    t_eval, t0 = 0.0, time.time()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(T):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if a.arm == "gse" and 0 < step < anneal_end and step % a.dT == 0:
            x = train.next()  # fresh batch, dense gradient
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(x[:, :-1])
            F.cross_entropy(lg.float().view(-1, lg.size(-1)), x[:, 1:].reshape(-1)).backward()
            alpha = a.alpha0 * 0.5 * (1 + math.cos(math.pi * step / anneal_end))
            sp.gse_update(alpha, a.gamma, opt)
            opt.zero_grad(set_to_none=True)
        if a.arm == "prune" and step == prune_step:
            sp.magnitude_prune(opt)

        for _ in range(a.accum):
            x = train.next()
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(x[:, :-1])
            loss = F.cross_entropy(lg.float().view(-1, lg.size(-1)), x[:, 1:].reshape(-1))
            (loss / a.accum).backward()
            run_loss += loss.detach()
            run_n += 1
        if sp and sp.active:
            sp.mask_grads()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % a.log_every == 0:
            tr_curve.append((step + 1, float(run_loss / run_n)))
            run_loss.zero_()
            run_n = 0
            print(f"step {step + 1:6d}  train {tr_curve[-1][1]:.4f}  lr {lr_at(step):.2e}", flush=True)
        if (step + 1) % a.eval_every == 0 and step + 1 < T:
            te = time.time()
            curve.append((step + 1, evaluate(model, val, a.eval_batches, dev)))
            t_eval += time.time() - te
            print(f"step {step + 1:6d}  val {curve[-1][1]:.4f}", flush=True)

    if dev == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - t0 - t_eval
    final = evaluate(model, val, a.final_batches, dev)
    curve.append((T, final))
    if sp:
        sp.check()
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None
    res = {"name": name, "args": vars(a), "params": n_params, "val_loss": final, "val_ppl": math.exp(final),
           "val_curve": curve, "train_curve": tr_curve, "train_seconds": train_time,
           "tokens_per_s": T * a.batch * a.seq * a.accum / train_time, "peak_gib": peak}
    if sp:
        res.update(sp.stats())
        res["gse_swaps"] = sp.swaps
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)
    ck = {"model": model.state_dict(), "config": {"vocab": meta["vocab_size"], "d": d, "layers": L, "heads": H, "seq": a.seq}}
    if sp:
        ck["masks"] = {n: (sp.M[p][sl] > 0).cpu() for n, p, sl in sp.groups}
    torch.save(ck, out / f"{name}.pt")
    print(f"done {name}: val loss {final:.4f} (ppl {math.exp(final):.2f}), {res['tokens_per_s']:.0f} tok/s"
          + (f", peak {peak:.2f} GiB" if peak else ""))
    if peak and peak > 6.5:
        print("warning: peak memory above 6.5 GiB, WDDM may spill to system RAM; lower --batch and raise --accum")


if __name__ == "__main__":
    main()
