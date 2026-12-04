"""Drug toxicity prediction on Tox21 (12 assays) with molecular fingerprints.

Models: Random Forest (per assay) and a multi-task MLP (masked loss).
Split: scaffold split (harder and more realistic than a random split).

Usage (Colab):
    !pip install -q rdkit
    !wget -q https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
    !python tox21_baseline.py --csv tox21.csv.gz
"""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else FP_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)


def scaffold_split(smiles_list, frac=(0.8, 0.1, 0.1)):
    groups = defaultdict(list)
    for i, s in enumerate(smiles_list):
        scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        groups[scaf].append(i)
    ordered = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n = len(smiles_list)
    train_cut, valid_cut = frac[0] * n, (frac[0] + frac[1]) * n
    train, valid, test = [], [], []
    for g in ordered:
        if len(train) + len(g) <= train_cut:
            train += g
        elif len(train) + len(valid) + len(g) <= valid_cut:
            valid += g
        else:
            test += g
    return np.array(train), np.array(valid), np.array(test)


def mean_auc(y_true, y_pred):
    """ROC-AUC per task, ignoring missing labels. Returns (mean, per-task list)."""
    aucs = []
    for t in range(y_true.shape[1]):
        mask = ~np.isnan(y_true[:, t])
        yt = y_true[mask, t]
        if len(np.unique(yt)) < 2:
            aucs.append(np.nan)
        else:
            aucs.append(roc_auc_score(yt, y_pred[mask, t]))
    return float(np.nanmean(aucs)), aucs


def train_rf(X, Y, idx_train, seed=0):
    models = []
    for t in range(Y.shape[1]):
        rows = idx_train[~np.isnan(Y[idx_train, t])]
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    n_jobs=-1, random_state=seed)
        rf.fit(X[rows], Y[rows, t].astype(int))
        models.append(rf)
    return models


def predict_rf(models, X):
    return np.stack([m.predict_proba(X)[:, 1] for m in models], axis=1)


def masked_bce(logits, y):
    mask = ~torch.isnan(y)
    y_clean = torch.where(mask, y, torch.zeros_like(y))
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def train_mlp(X, Y, tr, va, te, epochs=40, seed=0, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(512, Y.shape[1])).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(Xt[idx].to(DEVICE))).cpu().numpy()

    best_val, best_state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = masked_bce(model(Xt[b].to(DEVICE)), Yt[b].to(DEVICE))
            loss.backward()
            opt.step()
        val_auc, _ = mean_auc(Y[va], predict(va))
        if val_auc > best_val:
            best_val = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and epoch % 5 == 0:
            print(f"[MLP] epoch {epoch}/{epochs} | val mean AUC {val_auc:.3f}")
    model.load_state_dict(best_state)
    return predict(va), predict(te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tox21.csv.gz")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    feats = [featurize(s) for s in df["smiles"]]
    keep = [i for i, f in enumerate(feats) if f is not None]
    df = df.iloc[keep].reset_index(drop=True)
    X = np.stack([feats[i] for i in keep])
    Y = df[TASKS].values.astype(np.float32)
    print(f"{len(df)} valid molecules | {len(TASKS)} tasks | {np.isnan(Y).mean():.0%} labels missing")

    tr, va, te = scaffold_split(df["smiles"].tolist())
    print(f"Scaffold split: train {len(tr)} | val {len(va)} | test {len(te)}")

    # Random Forest
    rf_models = train_rf(X, Y, tr)
    rf_val, _ = mean_auc(Y[va], predict_rf(rf_models, X[va]))
    rf_test, rf_tasks = mean_auc(Y[te], predict_rf(rf_models, X[te]))

    # Multi-task MLP
    _, mlp_test_pred = train_mlp(X, Y, tr, va, te)
    mlp_test, mlp_tasks = mean_auc(Y[te], mlp_test_pred)

    res = pd.DataFrame({"task": TASKS, "RF_AUC": rf_tasks, "MLP_AUC": mlp_tasks})
    res.loc[len(res)] = ["MEAN", rf_test, mlp_test]
    print("\n=== Test ROC-AUC (scaffold split) ===")
    print(res.round(3).to_string(index=False))
    res.to_csv(args.out, index=False)
    print(f"\nRF val mean AUC: {rf_val:.3f}. Saved {args.out}")

    # Demo: predict toxicity profile for a new molecule
    demo = {"aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
            "bisphenol A": "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"}
    for name, smi in demo.items():
        x = featurize(smi)[None, :]
        probs = predict_rf(rf_models, x)[0]
        top = sorted(zip(TASKS, probs), key=lambda p: -p[1])[:3]
        print(f"{name}: " + ", ".join(f"{t} {p:.2f}" for t, p in top))


if __name__ == "__main__":
    main()
