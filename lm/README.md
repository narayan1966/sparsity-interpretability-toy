# Small language model experiment

Does the toy-model finding carry over to a real next-token model? This folder trains a small GPT-style
model on TinyStories with dense weights, a fixed random sparse pattern, Guided Stochastic Exploration (GSE),
or one-shot magnitude pruning, then measures how cleanly individual feed-forward neurons map to token classes.
Section "A small language model" of the [paper](../Does_Sparse_Training_Make_Neurons_Easier_to_Read_v11_LM.pdf) describes the results.

## Files

| File | Purpose |
|---|---|
| `prep_data.py` | Downloads TinyStories, trains an 8192-token byte-level BPE tokenizer, writes `train.bin` and `val.bin` |
| `train_lm.py` | Trains one model (dense, static, gse or prune) and writes a JSON result and a checkpoint |
| `analyze_clean.py` | Ablation spread, activation spread and live-neuron fraction for trained checkpoints |

## Setup

```
pip install torch numpy tokenizers
python prep_data.py --out data/tinystories
```

The model has about 5.4M parameters, 3.3M of them outside the token embedding (d=256, 4 layers, 4 heads, vocabulary 8192, context 512).
It was run on an 8 GB laptop GPU. Keep peak memory under about 6 GiB on Windows
(the script warns above 6.5 GiB; lower `--batch` and raise `--accum` if needed).

## Runs

```
# dense reference
python train_lm.py --data data/tinystories --size tiny --arm dense --steps 10000

# feed-forward layers at 75% sparsity (density 0.25 means a quarter of the weights are kept)
python train_lm.py --data data/tinystories --size tiny --arm static --target mlp --density 0.25 --steps 10000
python train_lm.py --data data/tinystories --size tiny --arm gse    --target mlp --density 0.25 --steps 10000
python train_lm.py --data data/tinystories --size tiny --arm prune  --target mlp --density 0.25 --steps 10000

# all weight matrices (feed-forward, attention q/k/v/output, token embedding) at 75% sparsity
python train_lm.py --data data/tinystories --size tiny --arm gse --target mlp,attn,emb --density 0.25 --steps 10000

# three seeds
python train_lm.py ... --seed 1
python train_lm.py ... --seed 2

# longer training goes to its own folder, since run names do not include the step count
python train_lm.py ... --steps 30000 --out runs_long
```

Runs whose result file already exists are skipped unless `--force` is given.
Quick check that everything works (a couple of minutes on CPU):

```
python train_lm.py --data data/tinystories --size nano --arm gse --steps 60 --seq 64 --batch 8 --dT 10 --force
```

## Cleanliness analysis

```
python analyze_clean.py --data data/tinystories --ckpts "runs/*.pt" --out clean.json --neurons 512
```

`--neurons 512` samples 512 neurons per layer (about 140 s per checkpoint on the laptop GPU). Omit it to ablate all 1024 per layer.
A neuron is counted as live if removing it raises validation loss by more than 1e-4 nats.

## Results (validation loss, nats; lower is better)

Three seeds unless noted. TinyStories validation windows are fixed, so runs are directly comparable.

| Setting | Dense | Prune-after | Static | GSE | GSE minus static |
|---|---|---|---|---|---|
| Feed-forward, 75% sparse, 10k steps | 1.564 | 1.664 | 1.692 | 1.680 | -0.011 |
| Feed-forward, 90% sparse, 10k steps, seed 0 | 1.564 | n/a | 1.770 | 1.767 | -0.003 |
| All matrices, 75% sparse, 10k steps | 1.564 | n/a | 1.937 | 1.865 | -0.073 |
| All matrices, 75% sparse, 30k steps, seed 0 | 1.458 | 1.850 | 1.810 | 1.718 | -0.092 |

* With all matrices sparse, GSE recovers about a fifth of the gap between a fixed random pattern and the dense model (paired t-test across seeds, p = 0.005). With only the feed-forward layers sparse the gain is small and not significant (p = 0.13).
* Neither sparse arm made neurons cleaner by the ablation or activation measures. Sparse-from-start models actually have neurons that respond to more input token types.

See the paper for the full cleanliness table and caveats (one small model, one dataset, proxy measures).

## Not included

`data/` and `runs*/` are not committed (see `.gitignore`).
