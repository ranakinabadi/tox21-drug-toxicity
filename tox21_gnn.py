"""GNN (GIN, PyTorch Geometric) vs Random Forest vs MLP on Tox21, paired by seed.

For each seed, all models use the SAME randomized scaffold split (same function and
seed as tox21_multiseed.py), the same molecules, the same masked loss, and the same
rule for picking the best epoch (best validation mean AUC).

Needs tox21_baseline.py and tox21_multiseed.py in the same folder.

Usage (Colab, GPU runtime recommended):
    !pip install -q rdkit torch_geometric
    !python tox21_gnn.py --csv tox21.csv.gz --seeds 5
    # GNN only (skip re-training RF/MLP):
    !python tox21_gnn.py --csv tox21.csv.gz --seeds 5 --gnn_only
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool

from tox21_baseline import (DEVICE, TASKS, featurize, masked_bce, mean_auc,
                            predict_rf, train_mlp, train_rf)
from tox21_multiseed import balanced_scaffold_split, fmt

ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53]
HYBRIDS = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
           Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
           Chem.rdchem.HybridizationType.SP3D2]


def onehot(value, choices):
    vec = [float(value == c) for c in choices]
    return vec + [float(not any(vec))]  # last slot = "other"


def atom_features(a):
    return (onehot(a.GetAtomicNum(), ATOMS)
            + onehot(a.GetDegree(), [0, 1, 2, 3, 4, 5])
            + onehot(a.GetFormalCharge(), [-1, 0, 1])
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + onehot(a.GetHybridization(), HYBRIDS)
            + [float(a.GetIsAromatic()), float(a.IsInRing())])


def mol_to_graph(smiles, y):
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    edge_index = (torch.tensor([src, dst], dtype=torch.long) if src
                  else torch.empty((2, 0), dtype=torch.long))
    return Data(x=x, edge_index=edge_index, y=torch.tensor(y, dtype=torch.float).unsqueeze(0))


class GIN(nn.Module):
    def __init__(self, in_dim, n_tasks, hidden=128, layers=3, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.embed = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            GINConv(nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden),
                                  nn.ReLU(), nn.Linear(hidden, hidden)))
            for _ in range(layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_tasks))

    def forward(self, data):
        x = self.embed(data.x)
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(x, data.edge_index)))
            x = x + F.dropout(h, self.dropout, training=self.training)  # residual
        return self.head(global_mean_pool(x, data.batch))


def predict_gnn(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            out.append(torch.sigmoid(model(batch.to(DEVICE))).cpu().numpy())
    return np.concatenate(out)


def train_gnn(graphs, Y, tr, va, te, seed, epochs=60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mk = lambda idx, shuffle: DataLoader([graphs[i] for i in idx], batch_size=64, shuffle=shuffle)
    tr_dl, va_dl, te_dl = mk(tr, True), mk(va, False), mk(te, False)

    model = GIN(graphs[0].x.shape[1], len(TASKS)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_val, best_test_pred = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tr_dl:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            masked_bce(model(batch), batch.y).backward()
            opt.step()
        val_auc, _ = mean_auc(Y[va], predict_gnn(model, va_dl))
        if val_auc > best_val:
            best_val, best_test_pred = val_auc, predict_gnn(model, te_dl)
    return best_test_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tox21.csv.gz")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--gnn_only", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    feats = [featurize(s) for s in df["smiles"]]
    keep = [i for i, f in enumerate(feats) if f is not None]
    df = df.iloc[keep].reset_index(drop=True)
    X = np.stack([feats[i] for i in keep])
    Y = df[TASKS].values.astype(np.float32)
    smiles = df["smiles"].tolist()
    graphs = [mol_to_graph(s, Y[i]) for i, s in enumerate(smiles)]
    print(f"{len(df)} molecules | {graphs[0].x.shape[1]} atom features | device {DEVICE}")

    res = {"GNN": []}
    if not args.gnn_only:
        res.update({"RF": [], "MLP": []})

    for seed in range(args.seeds):
        tr, va, te = balanced_scaffold_split(smiles, seed)
        line = f"seed {seed} | split {len(tr)}/{len(va)}/{len(te)}"
        if not args.gnn_only:
            rf = train_rf(X, Y, tr, seed=seed)
            m, t = mean_auc(Y[te], predict_rf(rf, X[te]))
            res["RF"].append(t)
            line += f" | RF {m:.3f}"
            _, mlp_pred = train_mlp(X, Y, tr, va, te, seed=seed, verbose=False)
            m, t = mean_auc(Y[te], mlp_pred)
            res["MLP"].append(t)
            line += f" | MLP {m:.3f}"
        m, t = mean_auc(Y[te], train_gnn(graphs, Y, tr, va, te, seed, args.epochs))
        res["GNN"].append(t)
        print(line + f" | GNN {m:.3f}")

    arr = {k: np.array(v) for k, v in res.items()}  # (seeds, tasks)
    rows = [{"task": t, **{k: fmt(a[:, i]) for k, a in arr.items()}} for i, t in enumerate(TASKS)]
    seed_means = {k: np.nanmean(a, axis=1) for k, a in arr.items()}
    rows.append({"task": "MEAN", **{k: fmt(v) for k, v in seed_means.items()}})
    out = pd.DataFrame(rows)
    print(f"\n=== Test ROC-AUC, mean ± std over {args.seeds} seeds ===")
    print(out.to_string(index=False))
    out.to_csv("results_gnn.csv", index=False)

    print("\n=== Paired comparison (same split and seed) ===")
    for other in ("RF", "MLP"):
        if other in seed_means:
            d = seed_means["GNN"] - seed_means[other]
            print(f"GNN - {other}: {d.mean():+.3f} ± {d.std():.3f} | "
                  f"GNN better in {int((d > 0).sum())}/{len(d)} seeds")
    if args.gnn_only:
        print("(--gnn_only: compare with your earlier per-seed RF/MLP numbers; "
              "same seeds give the same splits.)")
    print("Saved results_gnn.csv")


if __name__ == "__main__":
    main()
