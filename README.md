# Tox21 Drug Toxicity Prediction: Fingerprints vs. Graph Neural Networks

Predicting the toxicity of drug-like molecules from their structure on the real-world **Tox21** dataset (12 toxicity assays), and comparing three models under a scaffold-split protocol, averaged over 5 paired seeds:

- **Random Forest** on Morgan (ECFP-like) fingerprints
- **Multi-task MLP** on the same fingerprints
- **Graph Neural Network** (GIN, PyTorch Geometric) on molecular graphs

> **Disclaimer:** this is a research/educational project. It must not be used to make real safety or medical decisions.

## Key results

Test ROC-AUC, mean ± std over 5 seeds. Each seed uses a different randomized scaffold split and different model initialization, and all three models share the same split for a given seed.

| Assay | Positives (rate) | GNN | Random Forest | MLP |
|---|---|---|---|---|
| NR-AR | 308 (4.2%) | 0.777 ± 0.077 | 0.763 ± 0.083 | 0.776 ± 0.095 |
| NR-AR-LBD | 237 (3.5%) | 0.838 ± 0.055 | 0.856 ± 0.063 | 0.797 ± 0.049 |
| NR-AhR | 768 (11.7%) | 0.872 ± 0.014 | 0.859 ± 0.027 | 0.836 ± 0.031 |
| NR-Aromatase | 300 (5.2%) | 0.790 ± 0.047 | 0.706 ± 0.048 | 0.734 ± 0.026 |
| NR-ER | 791 (12.8%) | 0.729 ± 0.031 | 0.698 ± 0.044 | 0.675 ± 0.036 |
| NR-ER-LBD | 349 (5.0%) | 0.797 ± 0.021 | 0.773 ± 0.045 | 0.750 ± 0.041 |
| NR-PPAR-gamma | 186 (2.9%) | 0.854 ± 0.048 | 0.828 ± 0.034 | 0.788 ± 0.046 |
| SR-ARE | 942 (16.2%) | 0.785 ± 0.018 | 0.767 ± 0.020 | 0.740 ± 0.036 |
| SR-ATAD5 | 264 (3.7%) | 0.839 ± 0.029 | 0.787 ± 0.026 | 0.755 ± 0.041 |
| SR-HSE | 372 (5.8%) | 0.807 ± 0.016 | 0.728 ± 0.018 | 0.711 ± 0.031 |
| SR-MMP | 918 (15.8%) | 0.876 ± 0.020 | 0.837 ± 0.029 | 0.820 ± 0.019 |
| SR-p53 | 423 (6.3%) | 0.831 ± 0.022 | 0.797 ± 0.046 | 0.740 ± 0.028 |
| **Mean** | | **0.816 ± 0.005** | **0.783 ± 0.016** | **0.760 ± 0.012** |

Paired comparison (same split and seed):

- GNN − Random Forest: **+0.033 ± 0.019**, GNN better in 4 of 5 seeds (one seed was essentially tied)
- GNN − MLP: **+0.056 ± 0.011**, GNN better in 5 of 5 seeds

What this does and does not show:

- With default hyperparameters, the GNN was consistently better than the MLP and usually better than the Random Forest. The GNN was best on 11 of 12 assays; the Random Forest was best on NR-AR-LBD, within noise.
- Assays with few positives (NR-AR, NR-AR-LBD, NR-PPAR-gamma) have large standard deviations, so per-assay differences there should not be over-interpreted.
- No hyperparameter tuning was done for any model. A tuned fingerprint model could narrow the gap, so these results say "GNN > baselines with default settings on this protocol", not "GNNs are better in general".
- Only 5 seeds were used, and the seeds' splits overlap, so the standard deviations are approximate.

Raw numbers are in [`results/`](results/).

## Data

[Tox21](https://tripod.nih.gov/tox21/challenge/) as distributed by [MoleculeNet](https://moleculenet.org/): 7,831 molecules, 7,823 of which RDKit parses successfully, with binary labels for 12 assays (nuclear receptor and stress response pathways). About 17% of labels are missing, and positives are rare (3% to 16% per assay). Missing labels are masked out of the loss and the metric.

```bash
wget https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
```

The data file is not included in this repository (see `.gitignore`).

## Methods

- **Features:** Morgan fingerprints (radius 2, 2048 bits) for the RF and MLP; for the GNN, 35 atom features (element, degree, formal charge, hydrogen count, hybridization, aromaticity, ring membership) with bonds as undirected edges.
- **Split:** randomized *balanced scaffold split* (80/10/10, Bemis-Murcko scaffolds). Different seeds give different splits. Scaffold splits place structurally different molecules in train and test, which is harder and more realistic than a random split.
- **Random Forest:** one classifier per assay (300 trees, balanced class weights), trained on molecules labeled for that assay.
- **MLP:** one hidden layer (512 units, dropout 0.3), 12 outputs, masked binary cross-entropy, Adam, 40 epochs.
- **GNN:** 3 GIN layers (hidden size 128, residual connections, batch norm), mean pooling, 12 outputs, the same masked loss, Adam, 60 epochs.
- **Model selection:** for the MLP and GNN, the epoch with the best validation mean AUC is used. The test set is never used for selection.
- **Metric:** ROC-AUC per assay on the test set (missing labels ignored), then averaged over assays; mean ± std over seeds.

## Reproduce

### Google Colab (easiest)

Open `colab_run.ipynb` in Colab with a GPU runtime (Runtime → Change runtime type → T4), or run:

```python
!pip install -q rdkit torch_geometric
!git clone https://github.com/RanaKinabadi/tox21-drug-toxicity.git
%cd tox21-drug-toxicity
!wget -q https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
!python tox21_gnn.py --csv tox21.csv.gz --seeds 5
```

Expected run time is roughly 15 to 25 minutes on a T4 (the Random Forest takes most of it). Add `--gnn_only` to skip retraining the RF and MLP.

### Local

```bash
pip install -r requirements.txt
wget https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
python tox21_baseline.py --csv tox21.csv.gz            # RF + MLP, single deterministic scaffold split
python tox21_multiseed.py --csv tox21.csv.gz --seeds 5 # RF vs MLP, 5 seeds + positives table
python tox21_gnn.py --csv tox21.csv.gz --seeds 5       # RF vs MLP vs GNN, paired
```

A GPU is recommended for the GNN but not required.

## Repository structure

```
tox21_baseline.py    # fingerprints, scaffold split, Random Forest and MLP baselines
tox21_multiseed.py   # randomized scaffold splits, multi-seed RF vs MLP, positives per assay
tox21_gnn.py         # GIN GNN vs RF vs MLP, paired by seed
colab_run.ipynb      # runs the whole pipeline in Colab
requirements.txt
results/             # result tables from the runs reported above
LICENSE
```

## A note on the first run

`tox21_baseline.py` uses a *deterministic* scaffold split that sorts scaffolds by size, so the rarest scaffolds end up in the test set. That is a harder test, and it gave a mean AUC of 0.709 (RF) and 0.701 (MLP) (`results/results_single_split.csv`). The randomized balanced split used for the multi-seed results is easier, so its numbers (RF 0.783, MLP 0.760) are **not** comparable to the single-split numbers or to published results that use a different split. Always compare models under the same split protocol.

The baseline script also prints toxicity profiles for aspirin and bisphenol A as a sanity check. Bisphenol A is a well-known compound that is likely in the training data, so that output shows the model is directionally sensible, not that it generalizes.

## Limitations

- One dataset of about 7.8k molecules; results may not transfer to other datasets or to real screening settings.
- No hyperparameter tuning and no pretrained or edge-feature-aware GNNs. Stronger baselines and models are possible.
- Five seeds only; the test sets are small (about 780 molecules), and several assays have very few positives.
- Labels come from in-vitro assays and are not direct evidence of toxicity in humans.

## References

- Wu et al., *MoleculeNet: a benchmark for molecular machine learning*, Chemical Science, 2018.
- Tox21 Data Challenge (2014).
- Xu et al., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019.

## License

MIT, see [LICENSE](LICENSE).
