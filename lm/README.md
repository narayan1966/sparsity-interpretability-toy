Small language model experiment

The lm/ folder repeats the comparison in a small GPT-style model trained on TinyStories (dense, fixed sparse pattern, GSE, and prune-after). With all weight matrices 75% sparse, GSE reaches a validation loss 0.07 lower than a fixed pattern (three seeds, p = 0.005), but neither approach makes feed-forward neurons cleaner by the ablation and activation measures. Scripts, commands and the results table are in lm/README.md.

Paper:Does_Sparse_Training_Make_Neurons_Easier_to_Read_v11_LM.pdf
