"""Upgrade: multi-seed evaluation + positives-per-assay table.

Each seed uses a different randomized (balanced) scaffold split AND different model
randomness, so the reported std covers both split noise and training noise.

Needs tox21_baseline.py in the same folder.

Usage (Colab):
    !python tox21_multiseed.py --csv tox21.csv.gz --seeds 5
"""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold

from tox21_baseline import TASKS, featurize, mean_auc, predict_rf, train_mlp, train_rf


def balanced_scaffold_split(smiles_list, seed, frac=(0.8, 0.1, 0.1)):
    """Randomized scaffold split: large scaffold groups go to train first,
    the rest are shuffled, so different seeds give different splits."""
    groups = defaultdict(list)
    for i, s in enumerate(smiles_list):
        scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        groups[scaf].append(i)
    n = len(smiles_list)
    train_size, val_size = frac[0] * n, frac[1] * n
    groups = list(groups.values())
    big = [g for g in groups if len(g) > val_size / 2]
    small = [g for g in groups if len(g) <= val_size / 2]
    rng = np.random.RandomState(seed)
    rng.shuffle(big)
    rng.shuffle(small)
    train, valid, test = [], [], []
    for g in big + small:
        if len(train) + len(g) <= train_size:
            train += g
        elif len(valid) + len(g) <= val_size:
            valid += g
        else:
            test += g
    return np.array(train), np.array(valid), np.array(test)


def fmt(arr):
    return f"{np.nanmean(arr):.3f} ± {np.nanstd(arr):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tox21.csv.gz")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    feats = [featurize(s) for s in df["smiles"]]
    keep = [i for i, f in enumerate(feats) if f is not None]
    df = df.iloc[keep].reset_index(drop=True)
    X = np.stack([feats[i] for i in keep])
    Y = df[TASKS].values.astype(np.float32)
    smiles = df["smiles"].tolist()
    print(f"{len(df)} valid molecules | {len(TASKS)} tasks")

    # 1) Positives per assay (whole dataset)
    labeled = (~np.isnan(Y)).sum(0)
    positives = np.nansum(Y, axis=0).astype(int)
    pos_table = pd.DataFrame({"task": TASKS, "labeled": labeled, "positives": positives,
                              "positive_rate": (positives / labeled).round(3)})
    print("\n=== Positives per assay ===")
    print(pos_table.to_string(index=False))
    pos_table.to_csv("positives_per_task.csv", index=False)

    # 2) Multi-seed evaluation
    rf_all, mlp_all = [], []
    for seed in range(args.seeds):
        tr, va, te = balanced_scaffold_split(smiles, seed)
        rf = train_rf(X, Y, tr, seed=seed)
        rf_mean, rf_tasks = mean_auc(Y[te], predict_rf(rf, X[te]))
        _, mlp_pred = train_mlp(X, Y, tr, va, te, seed=seed, verbose=False)
        mlp_mean, mlp_tasks = mean_auc(Y[te], mlp_pred)
        rf_all.append(rf_tasks)
        mlp_all.append(mlp_tasks)
        print(f"seed {seed} | split {len(tr)}/{len(va)}/{len(te)} | "
              f"RF {rf_mean:.3f} | MLP {mlp_mean:.3f}")

    rf_all, mlp_all = np.array(rf_all), np.array(mlp_all)  # (seeds, tasks)
    rows = [{"task": t, "positives": int(positives[i]),
             "RF_AUC": fmt(rf_all[:, i]), "MLP_AUC": fmt(mlp_all[:, i]),
             "RF-MLP": f"{np.nanmean(rf_all[:, i] - mlp_all[:, i]):+.3f}"}
            for i, t in enumerate(TASKS)]
    rf_seed_means, mlp_seed_means = np.nanmean(rf_all, 1), np.nanmean(mlp_all, 1)
    rows.append({"task": "MEAN", "positives": "", "RF_AUC": fmt(rf_seed_means),
                 "MLP_AUC": fmt(mlp_seed_means),
                 "RF-MLP": f"{np.mean(rf_seed_means - mlp_seed_means):+.3f}"})
    res = pd.DataFrame(rows)
    print(f"\n=== Test ROC-AUC, mean ± std over {args.seeds} seeds ===")
    print(res.to_string(index=False))
    res.to_csv("results_multiseed.csv", index=False)

    wins = int((rf_seed_means > mlp_seed_means).sum())
    print(f"\nRF beat MLP on mean AUC in {wins}/{args.seeds} seeds.")
    print("Saved positives_per_task.csv and results_multiseed.csv")


if __name__ == "__main__":
    main()
