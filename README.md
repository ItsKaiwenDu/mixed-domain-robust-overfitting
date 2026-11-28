![Banner](assets/banner.png)

# Robust Overfitting Under Pixel-Space, Low-Frequency, and Mixed-Domain Training

[![Paper](https://img.shields.io/badge/Paper-LaTeX-blue)](report/main.tex)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.2463819.svg)](https://doi.org/10.5281/zenodo.2463819)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Hugging%20Face-yellow)](https://huggingface.co/KaiwenDu/mixed-domain-robust-overfitting-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, evaluation summaries, diagnostic checks, and manuscript source for **"Robust Overfitting Under Pixel-Space, Low-Frequency, and Mixed-Domain Training"** (Du, 2026). We train PreActResNet-18 on CIFAR-10 for 200 epochs across five random seeds (42–46) under pixel-only projected gradient descent (PGD), smooth low-frequency discrete cosine transform (DCT)-masked PGD, and epoch-wise random alternation between the two. We show that the perturbation domain strongly governs robust-overfitting trajectories, and that once-per-epoch random domain mixing yields alternating domain-specialized states rather than stable simultaneous robustness.

## Main Results

Five-seed checkpoint evaluations across 40 checkpoints (epochs 5–200, every 5 epochs) on the full 10,000-image CIFAR-10 test set using single-start PGD-20 ($\epsilon = 8/255$, $\alpha = 2/255$):

**Panel A: Final Accuracy at Epoch 200 (Mean ± Sample SD across 5 seeds, %)**

| Condition | Clean | Pixel-PGD-20 | Low-Freq PGD-20 | Joint |
| :--- | :---: | :---: | :---: | :---: |
| **Pixel-only** | 84.40 ± 0.09 | 42.66 ± 0.22 | 76.48 ± 0.26 | 42.66 ± 0.22 |
| **Low-frequency-only** | 94.28 ± 0.22 | 0.00 ± 0.00 | 92.70 ± 0.28 | 0.00 ± 0.00 |
| **Mixed-domain** | 90.33 ± 3.45 | 19.33 ± 14.28 | 85.20 ± 4.29 | 19.33 ± 14.27 |

**Panel B: Peak Accuracy and mixed-domain-robust-overfitting Gaps (ROGs, percentage points)**

| Condition | Pixel Peak (Epoch) | Pixel ROG | Low-Freq Peak (Epoch) | Low-Freq ROG |
| :--- | :---: | :---: | :---: | :---: |
| **Pixel-only** | 51.22% (105) | 8.56 | 78.36% (155) | 1.88 |
| **Low-frequency-only** | 0.00% (5) | 0.00 | 92.74% (195) | 0.05 |
| **Mixed-domain** | 40.80% (85) | 21.47 | 86.92% (195) | 1.72 |

**Key Takeaways:**
- **Pixel-only control:** Reproduces classical robust overfitting, peaking at **51.22%** at epoch 105 across all five seeds before dropping **8.56 percentage points** to **42.66%** by epoch 200.
- **Low-frequency-only:** Achieves **92.74%** peak low-frequency accuracy (epoch 195) with a **0.05-point** ROG, but shows **0.00%** pixel-PGD-20 and joint accuracy at every checkpoint.
- **Mixed-domain:** Alternates between domain-specialized states driven by the most recent training epoch (**42.36%** mean pixel robustness after pixel epochs vs. **3.53%** after low-frequency epochs; point-biserial correlation $r = 0.971$). *(Note: per-example joint accuracy is labeled `union robustness` in exported CSV files and plot legends.)*

## Experimental Setup

- **Model & Dataset:** PreActResNet-18 (from Rice et al., 2020) trained on CIFAR-10 (50,000 training / 10,000 test images).
- **Optimization:** 200 epochs, batch size 128, SGD (momentum 0.9, weight decay $5\times10^{-4}$), initial LR 0.1 decayed by $0.1$ after epochs 100 and 150, seeds 42–46.
- **Training Conditions (PGD-10, $\epsilon = 8/255$, $\alpha = 2/255$):**
  1. `pixel-only`: standard $\ell_\infty$ pixel-space PGD-10.
  2. `low-frequency-only`: DCT-masked PGD-10 retaining the top-left $8\times8$ coefficients (64 of 1,024 per channel).
  3. `mixed-domain`: independent seeded coin flip (`random.Random(seed)`) choosing pixel or low-frequency PGD-10 once per epoch.

## Quickstart & Reproducing Experiments

### 1. Installation & Sanity Check

```bash
git clone https://github.com/ItsKaiwenDu/mixed-domain-robust-overfitting.git
cd mixed-domain-robust-overfitting

make setup                              # Create .venv and install dependencies
make verify                             # Verify imports, device, and forward pass
make diag MODE=mixed-domain SEED=42     # 1-epoch, 10%-data train + eval check
```

CIFAR-10 (~170 MB) downloads automatically to `data/` on the first run.

### 2. Training, Evaluation, Plotting, and Diagnostics

All workflows are exposed through the [Makefile](Makefile) with configurable `MODE` (`pixel-only`, `low-frequency-only`, `mixed-domain`), `SEED` (`42`–`46`), and `CUTOFF` (`8`):

```bash
make train MODE=pixel-only SEED=42          # Full 200-epoch adversarial training
make eval MODE=pixel-only SEED=42           # Evaluate 40 checkpoints with PGD-20
make plot MODE=pixel-only SEED=42           # Plot single-seed eval & training curves
make plot-overall MODE=pixel-only           # Generate 5-seed mean +/- SD plots
make plot-grouped                           # Group mixed-domain results by prior epoch
make plot-all                               # Regenerate all figures across all modes
make checks                                 # Run DCT algebra, leakage, and PGD-50 checks
make help                                   # List all targets and default variables
```

<details>
<summary>Direct Python CLI commands (without Make)</summary>

```bash
python3 scripts/train.py --training-mode mixed-domain --seed 42 --dct-cutoff 8
python3 scripts/evaluate.py --training-mode mixed-domain --seed 42 --dct-cutoff 8
python3 scripts/plot_results.py --training-mode mixed-domain --overall
python3 scripts/plot_results.py --training-mode mixed-domain --group-mixed-domain
python3 scripts/run_report_checks.py
```

</details>

**Output Layout:** Outputs are isolated by condition and run name:
```text
checkpoints/<training-mode>/[diagnostic/]<run-name>/epoch_<e>.pt
runs/<training-mode>/[diagnostic/]<run-name>/
report/<training-mode>/[diagnostic/]<run-name>/evaluation_results.csv
```

### 3. Pretrained Checkpoints & Cloud Runs

- **Pretrained Checkpoints:** All 600 checkpoints across the three conditions (5 seeds × 40 checkpoints) are hosted on [Hugging Face](https://huggingface.co/KaiwenDu/mixed-domain-robust-overfitting-checkpoints). An earlier single-seed replication is archived under [`report/pixel-only/baseline/`](report/pixel-only/baseline/).
- **Cloud Setup:** Full runs were executed on Lambda Labs NVIDIA A10 (24 GB) GPUs; see [`setup_lambda_labs.md`](setup_lambda_labs.md) for provisioning and background execution notes.
- **Supplemental Diagnostics:** [`report/checks/implementation_checks.json`](report/checks/implementation_checks.json) and [`report/checks/attack_strength_checks.csv`](report/checks/attack_strength_checks.csv) store the DCT algebra, clipping-leakage, and three-restart PGD-50 check outputs.

## Repository Structure

```text
mixed-domain-robust-overfitting/
├── Makefile                    # Unified targets for setup, train, eval, plot, and checks
├── requirements.txt            # Python dependencies
├── setup_lambda_labs.md        # Cloud GPU provisioning and execution guide
├── models/                     # PreActResNet-18 architecture (preact_resnet.py)
├── scripts/                    # train.py, dct_pgd.py, evaluate.py, plot_results.py,
│                               # run_report_checks.py, verify_setup.py
├── report/
│   ├── main.tex                # Research paper LaTeX source
│   ├── slides.pptx             # Presentation deck
│   ├── checks/                 # Saved DCT and PGD-50 diagnostic outputs
│   ├── pixel-only/             # Per-seed CSVs, plots, and 5-seed overall summaries
│   ├── low-frequency-only/     # Per-seed CSVs, plots, and 5-seed overall summaries
│   └── mixed-domain/           # Per-seed CSVs, plots, grouped plots, and summaries
├── notes/                      # Literature reading notes
├── goals.md                    # Weekly research objectives log
└── progress.md                 # Weekly execution log
```

## Citation

If you find this code, checkpoints, or analysis helpful, please cite:

```bibtex
@misc{du2026robustoverfitting,
  author       = {Kaiwen Du},
  title        = {Robust Overfitting Under Pixel-Space, Low-Frequency, and Mixed-Domain Training},
  year         = {2026},
  doi          = {10.5281/zenodo.2463819},
  url          = {https://doi.org/10.5281/zenodo.2463819},
  howpublished = {\url{https://github.com/ItsKaiwenDu/mixed-domain-robust-overfitting}}
}
```

## Acknowledgments & License

The author gratefully acknowledges **Dr. Nicholas Q. Tran** (Department of Mathematics and Computer Science, Santa Clara University) for mentorship and feedback on the research design, analysis, and presentation. The `PreActResNet-18` model implementation is adapted from [Rice et al. (2020)](https://proceedings.mlr.press/v119/rice20a.html).

Released under the [MIT License](LICENSE).
