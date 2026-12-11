<div align="center">

# Pediatric CXR SSL Analysis

**Code for _Continued Self-Supervised Pretraining of a Chest-Radiograph Foundation Encoder for Pediatric Pneumonia: Controlled Ablations and External Validation._**

[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/SunE1294/pediatric-cxr-ssl-analysis)
[![PyTorch](https://img.shields.io/badge/PyTorch-Framework-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Experiments-Kaggle%20Notebooks-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

</div>

---

## What this code does

A chest-radiograph foundation encoder may perform differently when it is adapted to pediatric images. This repository contains the experiments used to test whether continued self-supervised pretraining improves pediatric pneumonia classification, where the improvement comes from, and whether it transfers to external cohorts.

It does five things:

1. **Continues pretraining CXformer-S on unlabeled pediatric radiographs.** The study starts from `m42-health/CXformer-small` (CXformer-S, ViT-S/14) and adapts the last 8 of 12 transformer blocks using the 4,468 Kermany training images without using their labels.
2. **Compares ten self-supervised objectives.** It evaluates InfoNCE, variance/covariance regularization, DenseCL-style local matching, optimal-transport objectives, patch eligibility, and CV-SIM attention-derived marginals.
3. **Tests alternative explanations for the gain.** Matched adult-image controls, training-epoch snapshots, and an alternative preprocessing branch examine whether the improvement is specific to pediatric images or to one training setup.
4. **Compares downstream protocols.** Frozen linear probing is compared with naive end-to-end fine-tuning and linear probing followed by fine-tuning (LP-FT).
5. **Evaluates transfer and model behaviour.** The encoders are tested on the Kermany test set and two external pediatric cohorts, with threshold-transfer and image-intervention audits.

The main external result: InfoNCE adaptation increased frozen-probe AUROC on strict VinDr-PCXR from **0.715 to 0.771** (paired difference **+0.056**, 95% CI 0.039–0.074; five SSL runs). Adult-image controls reached similar AUROC, while the adapted initialization did not retain its advantage under the two tested fine-tuning protocols.

> **Research use only.** This repository is not a clinically validated diagnostic system. Do not use its models for diagnosis or patient-care decisions.

## What the encoder is

The study does not introduce a new backbone architecture. It continues pretraining an existing chest-radiograph foundation encoder and compares the resulting representations under controlled downstream protocols.

| Component | Configuration |
|---|---|
| Foundation encoder | CXformer-S, Vision Transformer (ViT-S/14) |
| Pretrained weights | `m42-health/CXformer-small` |
| Encoder size | 22 million parameters |
| Trainable backbone | Last 8 of 12 transformer blocks and final LayerNorm |
| Frozen backbone | First 4 transformer blocks |
| Input resolution | 308 × 308 pixels |
| Patch size / tokens | 14 / 484 |
| Primary SSL objective | Symmetric InfoNCE, temperature 0.2 |

Two independently augmented views are created per image. Augmentations include random resized crop, rotation, brightness/contrast variation, and Gaussian blur. Horizontal flipping is not used.

## Where the data comes from

The datasets are not redistributed in this repository. Download them from their original sources and follow the relevant licence, access, and data-use conditions.

| Dataset | Role and size in this study | Source / access |
|---|---|---|
| **Kermany pediatric CXR** | Primary SSL pool (4,468 train); downstream validation (738) and test (624) | [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2); the experiments use the 5,856-image Kaggle distribution |
| **Nigerian Under-5 Children Pneumonia CXR** | External evaluation; 190 images (97 Pneumonia, 93 Normal) | [Zenodo](https://doi.org/10.5281/zenodo.14185822); CC BY 4.0 |
| **VinDr-PCXR / PediCXR** | External evaluation; strict: 6,444 images; broad: 7,138 images | [PhysioNet](https://doi.org/10.13026/k8qc-na36); credentialed access / data-use conditions |
| **NIH ChestX-ray14** | Adult-image SSL control; 4,468 unlabeled images | [Dataset paper](https://doi.org/10.1109/CVPR.2017.369) |
| **VinDr-CXR** | Adult-image SSL control; 4,468 unlabeled images | [PhysioNet](https://doi.org/10.13026/3akn-b287); access / data-use conditions apply |

No dataset credentials are embedded in the notebooks or this README. Where a source requires registration or credentialed access, users must obtain access directly from that source.

## Running it

The experiments were developed as **Kaggle notebooks**, not as a single local command-line pipeline. Some notebooks depend on datasets, checkpoints, or output folders created by earlier notebooks.

### Environment

The notebooks use PyTorch, Hugging Face Transformers, `timm`, scikit-learn, SciPy, NumPy, pandas, OpenCV, Matplotlib, and `pydicom` for DICOM-related workflows. GPU use is specified by the individual notebook (commonly Kaggle T4 or T4 × 2). Some notebooks install or check package versions and may require a runtime restart.

There is no verified, repository-level pinned `requirements.txt`. Use the setup cells in the notebook you intend to run rather than assuming a separate local installation command will reproduce the Kaggle environment.

### Run the experiments

1. **Open a notebook.** Start from the [GitHub repository](https://github.com/SunE1294/pediatric-cxr-ssl-analysis) and open the selected notebook in Kaggle.
2. **Attach the inputs.** Add the dataset(s) named in the notebook's opening instructions. For external evaluation, attach the corresponding external cohort.
3. **Select the runtime.** Choose the GPU runtime specified in that notebook and enable Internet access if the notebook needs to retrieve model weights or packages.
4. **Check the session configuration.** Some training notebooks use a `SESSION` setting. Read the setup and input-path cells before running.
5. **Run in dependency order.** Execute cells from top to bottom. If the notebook expects a checkpoint or output from an earlier session, attach that complete output folder before starting.
6. **Keep the generated artifacts.** Preserve the encoder checkpoints and outputs needed by downstream evaluation notebooks. Relevant checkpoint filenames include `ssl_backbone.pt` and, where required, `ssl_heads.pt`.

**A note on execution:** an evaluation notebook is not a training notebook, and later session notebooks may not run independently. The notebook's opening instructions define its required inputs and dependencies.

## Experiments

| Experiment | What it measures |
|---|---|
| **InfoNCE baseline and additional seeds** | Frozen-feature transfer and run-to-run variation for the primary SSL recipe |
| **Var/Cov and DenseCL-style objectives** | Effect of variance/covariance regularization and local in-batch feature matching |
| **Optimal-transport objectives** | Effect of masked/unmasked patch eligibility, positional cost, and CV-SIM marginals |
| **Adult-image controls** | Whether a matched SSL recipe on adult radiographs produces a similar gain |
| **Dose response** | Performance of one InfoNCE run at epochs 1, 2, 5, 10, 20, and 30 |
| **Fine-tuning and LP-FT** | Whether the frozen-probe gain persists when the encoder is fine-tuned |
| **External evaluation** | Transfer to the Nigerian and VinDr-PCXR pediatric cohorts |
| **Masking / degradation audits** | Sensitivity to regional masking, equal-area random blocks, and image degradation |
| **Reference encoders** | Comparison with ImageNet-pretrained encoders and frozen RAD-DINO |

### Main results

| Encoder / protocol | AUROC |
|---|---:|
| Non-adapted CXformer-S — Kermany test | 0.970 |
| InfoNCE-adapted CXformer-S — Kermany test | **0.986** |
| Non-adapted CXformer-S — strict VinDr-PCXR | 0.715 |
| InfoNCE-adapted CXformer-S — strict VinDr-PCXR | **0.771** |
| NIH ChestX-ray14 adult control — strict VinDr-PCXR | 0.782 |
| VinDr-CXR adult control — strict VinDr-PCXR | 0.781 |
| Frozen RAD-DINO — strict VinDr-PCXR | 0.795 |

All ten SSL objectives reached 0.761–0.782 AUROC on strict VinDr-PCXR. In one InfoNCE dose-response run, 88% of the final gain was present by epoch 2.

## Repository layout

The repository is notebook-based. The GitHub repository lists 23 notebooks; the supplied `all code.zip` contains 17 notebooks and is a subset of the GitHub collection.

```text
pediatric-cxr-ssl-analysis/
│
├── B1 seed 0.ipynb
├── B1 seed 1,2.ipynb
│
├── notebook-1-diagnostics-for-all-old-encoders-pad.ipynb
├── notebook2-ot-v2.ipynb
├── notebook3-session3-cvsim-eq.ipynb
├── notebook4-session4-masked-ot-controls (1).ipynb
├── notebook6-session5-seed-controls.ipynb
├── session 6 extra_infonce_otpos.ipynb
├── notebook7-vindr-external-and-cvsim-s5.ipynb
├── notebook8-vindr-lesion-boxes-only.ipynb
├── notebook11-session7-infonce-seeds.ipynb
├── notebook12-b2-dense-ssl-loss.ipynb
├── notebook13-b2-dense-ssl-loss-seed1.ipynb
├── notebook15-dense-without-varcov.ipynb
│
├── n16-controls-for-review.ipynb
├── n16b-supervised-mask-degradation.ipynb
├── N16c_eval_N22_encoders.ipynb
├── n17-sham-adult-adaptation.ipynb
├── n18-dose-response.ipynb
├── n19-finetune-2x2.ipynb
├── n20-extra-seeds.ipynb
├── n21-lpft-1.ipynb
└── n22-sham-adult-adaptation-control-on-unseen-adul.ipynb
```

**Notebook groups**

- `notebook2`–`notebook6`: OT, CV-SIM, masking, and seed experiments.
- `notebook7`–`notebook8`: VinDr-PCXR external evaluation and lesion-box analysis.
- `notebook11`–`notebook15`: InfoNCE seeds and DenseCL-style local objectives.
- `n16`–`n22`: consolidated controls, adult-image adaptation, dose response, fine-tuning, and LP-FT.
- `B1` notebooks: supervised ImageNet reference runs.

See the [repository file list](https://github.com/SunE1294/pediatric-cxr-ssl-analysis) for the current notebook versions. The ZIP archive does not contain every notebook shown above.

## Experimental setup

**SSL and labels.** Kermany training images are used without pneumonia labels during SSL. Labels are used later for downstream classifier training.

**Held-out evaluation.** The official Kermany test partition is not used for SSL, classifier fitting, or source-threshold selection. Kermany validation data is used for checkpoint and threshold selection.

**External threshold evaluation.** The Kermany-selected threshold is applied unchanged to external cohorts. The separate VinDr-PCXR local-calibration experiment uses labeled VinDr training data and evaluates on its official test partition.

**Notebook dependencies.** Some notebooks require checkpoints or outputs from earlier sessions. Follow the input instructions in each notebook and retain the generated files when moving between sessions.

## License

No repository-level code licence was confirmed in the supplied project materials. Until a licence is added by the repository owner, do not assume that the code is licensed for reuse. Dataset licences, credentialing requirements, and competition terms remain separate and must be followed.

---
