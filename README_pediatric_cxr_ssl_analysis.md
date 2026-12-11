# Pediatric Chest X-ray SSL Analysis

**Controlled evaluation of continued self-supervised pretraining for pediatric pneumonia classification, including objective ablations, adult-data controls, external transfer, and downstream training protocols.**

[![GitHub](https://img.shields.io/badge/GitHub-pediatric--cxr--ssl--analysis-181717?logo=github)](https://github.com/SunE1294/pediatric-cxr-ssl-analysis)

## Overview

This repository contains Jupyter notebooks for a study of **continued self-supervised learning (SSL) of a chest-radiograph foundation encoder for pediatric pneumonia classification**.

The study starts from **CXformer-S** and evaluates whether continued SSL on unlabeled pediatric chest radiographs improves downstream transfer. It also tests whether the observed gain is specific to pediatric images, whether it persists under different downstream training protocols, how SSL objective components affect performance, and how models respond to defined input interventions.

The manuscript evaluates ten continued-SSL objective configurations, matched adult-image controls, frozen linear probing, two fine-tuning protocols, reference encoders, two external pediatric cohorts, threshold transfer, calibration, and shortcut/robustness audits.

> **Research-use notice:** This repository describes experimental research, not a clinically validated diagnostic system. The reported results do not establish clinical readiness or clinical benefit. Do not use these models to make patient-care decisions.

## Research questions

1. **Source of the transfer gain:** Does continued SSL improve external pediatric transfer, and does the gain require pediatric pretraining images?
2. **Downstream use and operating point:** Does the gain persist after end-to-end fine-tuning? Do thresholds selected on the source cohort transfer to external cohorts?
3. **Objective components and model behavior:** How do global contrastive learning, local feature matching, variance-covariance regularization, patch eligibility, and attention-derived transport marginals affect transfer and behavior under defined image interventions?

## Main results

The following values are reported in the supplied manuscript draft. AUROC is the primary discrimination metric.

| Evaluation | Result reported in the manuscript |
|---|---:|
| Non-adapted CXformer-S, frozen probe, Kermany test | 0.970 (95% CI 0.956–0.982) |
| InfoNCE-adapted CXformer-S, frozen probe, Kermany test | 0.986 (95% CI 0.977–0.994; 5 SSL runs) |
| Non-adapted CXformer-S, frozen probe, strict VinDr-PCXR | 0.715 (95% CI 0.689–0.740) |
| InfoNCE-adapted CXformer-S, frozen probe, strict VinDr-PCXR | 0.771 (95% CI 0.748–0.795) |
| Paired strict VinDr-PCXR AUROC difference, InfoNCE vs non-adapted | +0.056 (95% CI 0.039–0.074; 5 runs) |
| Ten continued-SSL objective configurations, strict VinDr-PCXR | 0.761–0.782 |
| Adult NIH ChestX-ray14 adaptation control, strict VinDr-PCXR | 0.782 (95% CI 0.760–0.804) |
| Adult VinDr-CXR adaptation control (not listed among CXformer pretraining datasets), strict VinDr-PCXR | 0.781 (95% CI 0.760–0.802; G = 1.18) |
| Frozen RAD-DINO reference, strict VinDr-PCXR | 0.795 (95% CI 0.769–0.817) |

Additional findings reported in the manuscript:

- All ten continued-SSL objective configurations exceeded the non-adapted CXformer-S in the frozen-probe strict VinDr-PCXR evaluation.
- The adult-image controls reproduced a gain similar to pediatric-image adaptation. The unseen-pretraining-source VinDr-CXR control gave G = 1.18, supporting the interpretation that the observed gain was not specific to pediatric images in this experiment.
- In one InfoNCE dose-response run, 88% of the final strict VinDr-PCXR AUROC gain was present by epoch 2.
- The adaptation advantage did not persist under either tested end-to-end fine-tuning recipe: naive fine-tuning or linear probing followed by fine-tuning (LP-FT).
- RAD-DINO, without Kermany adaptation, outperformed the adapted CXformer-S variants on strict VinDr-PCXR AUROC.
- A threshold selected on Kermany validation transferred poorly to VinDr-PCXR. A separate local-threshold analysis, fitted on labeled VinDr training data and evaluated on the official test partition, reached 0.42 sensitivity at approximately 0.90 specificity for pediatric-adapted encoders. This is a different protocol from source-threshold transfer.
- The component analysis found that variance-covariance regularization interacted with the local term, the patch mask mattered for OT, and cross-view attention marginals did not provide a consistent benefit.

**Interpretation:** Continued SSL improved frozen-feature transfer in this study, but the gain was not uniquely pediatric and did not persist under the tested fine-tuning recipes. A stronger unadapted chest encoder performed better than the adapted CXformer-S variants. External discrimination and external operating-point calibration are separate issues.

## Datasets

| Dataset | Role | Manuscript details |
|---|---|---|
| Kermany pediatric chest radiographs | SSL image pool, downstream probe training, validation, and in-domain testing | 4,468 training images used for SSL with labels ignored; 738 validation images; 624 official test images |
| Nigerian Under-5 Children Pneumonia CXR dataset | External pediatric evaluation | 190 images: 97 Pneumonia and 93 Normal |
| VinDr-PCXR / PediCXR | External pediatric evaluation | Strict pooled analysis: 6,444 images (396 Pneumonia, 6,048 Normal); broad analysis: 7,138 images (1,090 Pneumonia-spectrum positives, 6,048 Normal) |
| NIH ChestX-ray14 adult sample | Adult-image SSL control | 4,468 unlabeled adult radiographs; source collection is included in the CXformer pretraining collection |
| VinDr-CXR adult sample | Adult-image SSL control | 4,468 unlabeled adult radiographs; source collection is not listed among the CXformer pretraining datasets |

### Dataset access

- **Kermany pediatric chest radiographs:** [Mendeley Data, version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2). The experiments used the 5,856-image Kaggle distribution identified in the manuscript as `chest-xray-pneumonia`.
- **Nigerian pediatric CXR dataset:** [Zenodo record](https://doi.org/10.5281/zenodo.14185822), released under CC BY 4.0.
- **VinDr-PCXR:** [PhysioNet record](https://doi.org/10.13026/k8qc-na36). Access is subject to its credentialed data-use requirements. The manuscript describes using PNG renderings from a public Kaggle mirror for the evaluated images.
- **VinDr-CXR:** [PhysioNet record](https://doi.org/10.13026/3akn-b287). Access is subject to its data-use requirements. The adult control was assembled through the VinBigData Chest X-ray Abnormalities Detection Kaggle competition data.
- **NIH ChestX-ray14:** See the [dataset paper](https://doi.org/10.1109/CVPR.2017.369).

The datasets are not included in this repository. Obtain them from their respective sources and comply with their licenses, access conditions, competition rules, and data-use agreements.

### Partitioning and data-use protocol

- The 4,468 Kermany training images are the only images used for the primary pediatric SSL adaptation; their labels are ignored during SSL.
- Kermany training labels are used to fit downstream classifiers. The Kermany validation partition is used for checkpoint and threshold selection. The official 624-image test partition is held out from SSL and downstream fitting.
- The Nigerian cohort is used for external evaluation only.
- VinDr-PCXR is used for external evaluation, with one explicitly separate exception: local threshold/calibration analysis uses the VinDr training partition for fitting and the official test partition for evaluation.
- NIH ChestX-ray14 and VinDr-CXR adult samples are used for SSL controls only; their labels are not used.
- The manuscript states that patient identifiers are not available for all cohorts. Kermany grouping uses a filename-derived identifier and is explicitly provisional; patient-level independence cannot be fully verified for the external cohorts.

## Methodology

### 1. Image harmonization

The main harmonization pipeline described in the manuscript is:

1. Read each radiograph as grayscale.
2. Resize the longest side to 600 pixels.
3. Re-encode as JPEG at quality 60.
4. Apply CLAHE with clip limit 2.0 and an 8 × 8 tile grid.
5. Resize without padding to a 320 × 320 cache.
6. Resize at runtime to 308 × 308 pixels.
7. Replicate to three channels and normalize using the CXformer-S image-processor statistics.

With a patch size of 14, the 308 × 308 input produces 484 patch tokens. The manuscript also evaluates an alternative preprocessing branch that applies CLAHE at original resolution and pads to a square before resizing; it is not claimed to reproduce the original CXformer-S pretraining transforms.

### 2. Continued self-supervised pretraining

- **Starting encoder:** CXformer-S, a ViT-S/14 chest-radiograph encoder with 22 million parameters.
- **Model weights:** The notebooks use the Hugging Face model identifier `m42-health/CXformer-small`.
- **Trainable backbone:** The last 8 of 12 transformer blocks and the final LayerNorm; earlier blocks remain frozen.
- **Primary SSL data:** 4,468 Kermany training images, without using their labels.
- **Training schedule:** 30 epochs, batch size 32, AdamW, five warm-up epochs followed by cosine decay, weight decay 0.05, gradient clipping at 1.0, and mixed precision.
- **Learning rates:** 2 × 10⁻⁵ for the backbone and 3 × 10⁻⁴ for the projector/expander and CV-SIM modules.
- **Primary recipe:** Symmetric InfoNCE with temperature 0.2.
- **Primary InfoNCE runs:** Five seeds (42–46). Other configurations use the run counts reported in the manuscript.

Two independently augmented views are generated for each training image. The augmentations include random resized crop, rotation, brightness/contrast variation, and Gaussian blur. Horizontal flipping is not used.

### 3. Continued-SSL objective configurations

The manuscript compares the non-adapted starting encoder with ten continued-SSL configurations:

1. InfoNCE (primary recipe)
2. InfoNCE + variance/covariance regularization
3. DenseCL-style local term without variance/covariance regularization
4. Masked uniform optimal transport (OT)
5. Unmasked uniform OT
6. Positional-cost OT
7. CV-SIM EQ OT
8. Original CV-SIM OT
9. DenseCL-style local term + variance/covariance regularization
10. Masked DenseCL-style local term + variance/covariance regularization

The local OT term uses Sinkhorn transport. CV-SIM supplies attention-derived transport marginals in the relevant configurations. The patch mask is an eligibility rule for visible patches, **not a lung segmentation mask**. The DenseCL-style implementation is an in-batch local contrastive term; the manuscript explicitly does not claim that it reproduces the original DenseCL system.

### 4. Downstream protocols and reference encoders

The manuscript evaluates:

- **Frozen linear probing:** A linear classifier on concatenated `[CLS, mean patch]` features.
- **Naive end-to-end fine-tuning:** All 12 CXformer-S blocks are trainable, with a newly initialized head.
- **LP-FT:** Fit a linear head on frozen features, then fine-tune the encoder and head together.
- **ImageNet-pretrained reference models:** ResNet-18, ConvNeXt V2-T, Swin V2-T, and EfficientNetV2-S.
- **RAD-DINO:** A frozen independent chest-radiograph encoder reference.
- **Adult-image controls:** Continued InfoNCE SSL using NIH ChestX-ray14 and VinDr-CXR samples.
- **Dose-response:** Snapshots from one InfoNCE run at epochs 1, 2, 5, 10, 20, and 30.
- **Shortcut and robustness audits:** Regional masking, equal-area random-block masking, normal-image degradation, aspect-ratio decodability, single-cue analyses, age-band analyses, and polarity checks.
- **Exploratory attribution:** Grad-CAM++-style patch-pathway attribution and CV-SIM attention comparison with lesion boxes.

## Repository structure

The GitHub repository contains the experiment notebooks. The supplied `all code.zip` archive contains a subset of these notebooks; it is not the complete GitHub notebook collection.

### Notebooks currently listed in the GitHub repository

| Notebook | Purpose described by the notebook / manuscript |
|---|---|
| `B1 seed 0.ipynb` | Supervised ImageNet reference-model runs, seed 0 |
| `B1 seed 1,2.ipynb` | Additional supervised reference-model runs, seeds 1 and 2 |
| `N16c_eval_N22_encoders.ipynb` | Evaluation of the unseen-adult-data VinDr-CXR control encoders |
| `n16-controls-for-review.ipynb` | Consolidated control analyses: preprocessing, references, adult sham, dose-response, masking, degradation, and related checks |
| `n16b-supervised-mask-degradation.ipynb` | Masking and degradation audits for supervised reference networks |
| `n17-sham-adult-adaptation.ipynb` | Adult-image SSL control using NIH ChestX-ray14 |
| `n18-dose-response.ipynb` | InfoNCE adaptation snapshots across training epochs |
| `n19-finetune-2x2.ipynb` | Naive end-to-end fine-tuning comparison: non-adapted vs InfoNCE-adapted CXformer-S |
| `n20-extra-seeds.ipynb` | Two additional InfoNCE seeds (45 and 46) |
| `n21-lpft-1.ipynb` | Linear probing followed by fine-tuning (LP-FT) |
| `n22-sham-adult-adaptation-control-on-unseen-adul.ipynb` | Adult-image SSL control using VinDr-CXR |
| `notebook-1-diagnostics-for-all-old-encoders-pad.ipynb` | Earlier encoder diagnostics using the padding pipeline; no SSL training |
| `notebook11-session7-infonce-seeds.ipynb` | Additional InfoNCE seed runs |
| `notebook12-b2-dense-ssl-loss.ipynb` | Dense/local SSL objective experiments |
| `notebook13-b2-dense-ssl-loss-seed1.ipynb` | Additional seed for dense/local SSL experiments |
| `notebook15-dense-without-varcov.ipynb` | DenseCL-style local objective without variance/covariance regularization |
| `notebook2-ot-v2.ipynb` | OT v2 objective experiments |
| `notebook3-session3-cvsim-eq.ipynb` | Image-adaptive CV-SIM EQ experiments |
| `notebook4-session4-masked-ot-controls (1).ipynb` | Visibility-mask and OT control experiments |
| `notebook6-session5-seed-controls.ipynb` | Additional seed and mask-control experiments |
| `notebook7-vindr-external-and-cvsim-s5.ipynb` | VinDr-PCXR external evaluation and CV-SIM/lesion-box analysis |
| `notebook8-vindr-lesion-boxes-only.ipynb` | VinDr-PCXR lesion-box analysis |
| `session 6 extra_infonce_otpos.ipynb` | Additional InfoNCE and positional-cost OT experiments |

See the [live repository file list](https://github.com/SunE1294/pediatric-cxr-ssl-analysis) for the current version of each notebook.

### Contents of the supplied `all code.zip`

The uploaded archive contains **17 `.ipynb` notebooks**:

- `n16-controls-for-review.ipynb`
- `n16b-supervised-mask-degradation.ipynb`
- `n16c-evaluation-of-the-n22-encode.ipynb`
- `n17-sham-adult-adaptation.ipynb`
- `n18-dose-response.ipynb`
- `n19-finetune-2x2.ipynb`
- `n20-extra-seeds.ipynb`
- `n21-lpft-1.ipynb`
- `n22-sham-adult-adaptation-control-on-unseen-adul.ipynb`
- `notebook-1-diagnostics-for-all-old-encoders-pad.ipynb`
- `notebook2-ot-v2.ipynb`
- `notebook3-session3-cvsim-eq.ipynb`
- `notebook4-session4-masked-ot-controls (1).ipynb`
- `notebook6-session5-seed-controls.ipynb`
- `notebook7-vindr-external-and-cvsim-s5.ipynb`
- `notebook8-vindr-lesion-boxes-only.ipynb`
- `session 6 extra_infonce_otpos.ipynb`

The GitHub repository additionally lists notebooks that are not present in the supplied ZIP, including the B1 supervised runs and notebooks 11, 12, 13, and 15. Notebook names and contents may evolve; use the repository as the current source for the published code.

## Running the notebooks

The notebooks are designed around **Kaggle notebook workflows** and attached Kaggle datasets / prior notebook outputs. They are not presented as a single command-line application or a one-command local pipeline.

### General execution workflow

1. Open the required notebook from the [GitHub repository](https://github.com/SunE1294/pediatric-cxr-ssl-analysis) in Kaggle.
2. Attach the dataset inputs named in that notebook's opening Markdown instructions.
3. For session-based SSL notebooks, attach the required outputs from earlier sessions. Preserve the expected checkpoint folders, including `ssl_backbone.pt` and, where required, `ssl_heads.pt`.
4. Select the GPU runtime specified by the notebook. The session notebooks commonly specify a T4 or T4 × 2 runtime and Internet access for model/package retrieval.
5. Read the notebook's opening instructions and configuration/session cell before running. Some notebooks require changing the `SESSION` setting; evaluation notebooks have different inputs and may not train models.
6. Run the cells in order and retain output artifacts required by later notebooks.

### Notebook-specific execution notes

- The session notebooks form a dependency chain: later sessions may require the saved outputs of earlier sessions. Their opening Markdown cells describe which session outputs and checkpoint directories must be attached.
- The external VinDr-PCXR evaluation notebook requires the VinDr-PCXR input and the relevant SSL session outputs; its opening instructions describe it as an evaluation run rather than an SSL training run.
- N17 uses the NIH ChestX-ray14 adult sample for the adult control. N22 uses VinDr-CXR DICOM images for the adult control that is not listed among the CXformer pretraining datasets.
- N18 saves snapshots from one 30-epoch InfoNCE run; the epoch snapshots are not independent short training runs.
- N19 and N21 compare the non-adapted and InfoNCE-adapted CXformer-S under different fine-tuning protocols.
- N16 and its companion evaluation notebooks expect previously generated model/checkpoint outputs and produce analysis artifacts.

### Software and environment

The manuscript states that the experiments use:

- PyTorch and mixed precision
- Hugging Face Transformers for CXformer-S and RAD-DINO
- `timm` for ImageNet reference networks
- scikit-learn and SciPy for probes and statistical analyses

The notebooks also contain imports and/or setup for supporting packages such as NumPy, pandas, OpenCV, Matplotlib, and `pydicom` for DICOM processing. Some notebooks install or check compatible versions of `transformers`, `accelerate`, `timm`, and `packaging`, and may require a runtime restart.

**There is no repository-level pinned `requirements.txt` confirmed by the supplied files.** For that reason, this README does not prescribe unverified package versions or claim that a local environment can reproduce the Kaggle notebooks without modification.

## Evaluation metrics and statistical analysis

The primary metric is **AUROC**. The manuscript also reports:

- AUPRC, with class prevalence stated
- Sensitivity at 95% specificity
- Sensitivity and specificity at the Kermany-selected threshold
- Accuracy and confusion-matrix-derived measures where relevant
- Positive predictive value (PPV)
- Calibration slope, calibration intercept, and Brier score

### Statistical approach

The main uncertainty estimates use hierarchical bootstrap intervals:

1. Resample training runs of a configuration.
2. Resample evaluation images within class.
3. Average AUROC over the resampled runs.

Paired contrasts use the same image resample for both configurations. The manuscript reports 1,500–2,000 bootstrap replicates. Single-run configurations have image-sampling uncertainty only. DeLong tests are exploratory. Component contrasts with only one to three runs per configuration are interpreted by consistency of direction rather than formal significance testing; no multiplicity-adjusted p-values are claimed.

### Threshold transfer vs local recalibration

These are separate analyses:

- **Source-threshold transfer:** The decision threshold is selected by maximizing Youden's index on Kermany validation and then applied unchanged to Kermany test and external cohorts.
- **Local threshold/calibration analysis:** VinDr-PCXR training labels are used to fit a target-specific threshold and Platt recalibration; the official VinDr-PCXR test partition is then used for evaluation.

The local analysis uses labeled target-cohort data and should not be described as zero-shot threshold transfer.

## Limitations

The manuscript identifies the following limitations:

- Continued pretraining is studied for one foundation-encoder family (CXformer-S), with RAD-DINO as one additional chest-encoder reference.
- Seed counts vary: five for primary InfoNCE, three for adult controls and fine-tuned models, one to three for other objective configurations, and one for RAD-DINO and the non-adapted encoder.
- The dose-response and alternative-preprocessing controls use single runs; component contrasts are directional.
- The fine-tuning and ImageNet reference recipes were not tuned, and GPU fine-tuning was not bitwise reproducible.
- Unsupervised domain adaptation was not compared.
- NIH ChestX-ray14 belongs to a collection included in CXformer pretraining; image-level overlap with the pretraining subset was not verified.
- The VinDr-CXR adult control is not listed among CXformer's pretraining collections, but it comes from the same country as VinDr-PCXR. Age was recorded for only 1,156 of 4,468 images, so adulthood could not be verified for every image.
- Adult and pediatric image pools differ in hospital and disease spectrum; the controls do not isolate age as the only varying factor.
- Patient-level independence could not be verified for all cohorts. Kermany grouping uses filename-derived identifiers; VinDr-PCXR and Nigeria did not provide usable patient identifiers in the evaluated releases.
- The Nigerian cohort is small (190 images) and lacks image-level acquisition-site information.
- VinDr-PCXR PNG renderings were compared with DICOM files in a random sample of 300 images; two Normal PNG images were missing.
- The strict VinDr-PCXR positive definition excludes co-diagnoses; strict and broad analyses overlap and are not independent cohorts.
- Regional masking is an intervention-based audit, not a lung segmentation analysis. The ellipse is a geometric proxy, and the patch eligibility mask used in SSL is not a lung mask.
- Attribution maps were exploratory and were not validated by radiologists.
- Local recalibration uses labeled target data and only 75 positive images in the official VinDr-PCXR test partition.
- No prospective or clinical evaluation was performed.

The findings should therefore be interpreted as a controlled research analysis of representation adaptation and external evaluation, not as evidence of clinical diagnostic performance.

## Citation

If you use the datasets, cite their original publications and dataset records. Key dataset references in the manuscript include:

- Kermany, D. S., et al. (2018). *Identifying medical diagnoses and treatable diseases by image-based deep learning*. **Cell, 172**(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
- Togunwa, T. O., et al. (2025). *Detection of pneumonia in children through chest radiographs using artificial intelligence in a low-resource setting: A pilot study*. **PLOS Digital Health, 4**(9), e0000713. https://doi.org/10.1371/journal.pdig.0000713
- Pham, H. H., Tran, T. T., & Nguyen, H. Q. (2022). *VinDr-PCXR: An open, large-scale pediatric chest X-ray dataset for interpretation of common thoracic diseases* (version 1.0.0). PhysioNet. https://doi.org/10.13026/k8qc-na36
- Nguyen, H. Q., et al. (2022). *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*. **Scientific Data, 9**, 429. https://doi.org/10.1038/s41597-022-01498-w

**Manuscript:** *Continued Self-Supervised Pretraining of a Chest-Radiograph Foundation Encoder for Pediatric Pneumonia: Controlled Ablations and External Validation.*

The supplied manuscript draft leaves the author list, affiliations, corresponding author, journal-dependent declarations, and final code/archive DOI to be completed. Its Data Availability section also states that per-run evaluation tables, configuration/seed inventories, and analysis scripts are available from the corresponding author on reasonable request.

## Data and code availability

- **Code repository:** [SunE1294/pediatric-cxr-ssl-analysis](https://github.com/SunE1294/pediatric-cxr-ssl-analysis)
- **Datasets:** Access the datasets through the links in the [Dataset access](#dataset-access) section. Dataset files are not redistributed here.
- **Model checkpoints and detailed run artifacts:** The manuscript states that per-run evaluation tables, configuration/seed inventories, and analysis scripts are available from the corresponding author on reasonable request. Do not assume that every checkpoint or result artifact is included in the repository.

## License

No repository-level license file was confirmed in the supplied repository listing. Unless the repository owner adds a license, reuse permissions for the code should not be assumed. Dataset licenses, credentialing requirements, and competition terms are separate and must be followed.
