"""Plot learning curves: mean +- std over seeds of `return-average` vs env steps.

    uv run python scripts/plot_progress.py data/hopper/<exp_name> [more experiment dirs...] -o hopper.png
Each experiment dir contains seed_*/progress.csv.
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("exp_dirs", nargs="+")
p.add_argument("--key", default="return-average")
p.add_argument("-o", "--out", default="learning_curves.png")
args = p.parse_args()

fig, ax = plt.subplots(figsize=(6, 4))
for exp in args.exp_dirs:
    runs = [pd.read_csv(f) for f in glob.glob(os.path.join(exp, "seed_*", "progress.csv"))]
    if not runs:
        print(f"no progress.csv under {exp}")
        continue
    n = min(len(r) for r in runs)
    df = pd.concat([r.iloc[:n][[args.key]].reset_index(drop=True) for r in runs], axis=1)
    x = runs[0]["total-samples"].iloc[:n]
    mean, std = df.mean(axis=1), df.std(axis=1).fillna(0)
    ax.plot(x, mean, label=f"{os.path.basename(exp.rstrip('/'))} ({len(runs)} seeds)")
    ax.fill_between(x, mean - std, mean + std, alpha=0.25)
ax.set_xlabel("environment steps")
ax.set_ylabel(args.key)
ax.legend()
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
