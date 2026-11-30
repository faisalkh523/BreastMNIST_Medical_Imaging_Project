# BreastMNIST_Medical_Imaging_Project
# Breast Ultrasound Classification on BreastMNIST: CNN vs ResNet-18 vs Vision Transformer

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Dataset](https://img.shields.io/badge/Dataset-BreastMNIST%20(MedMNIST%20v2)-green)
![Status](https://img.shields.io/badge/Status-Research%20prototype-lightgrey)

A comparative study of three deep learning architectures for **binary classification of breast ultrasound images (malignant vs normal/benign)** on the small, imbalanced BreastMNIST benchmark: a custom CNN trained from scratch, an ImageNet-pretrained **ResNet-18**, and an ImageNet-pretrained **ViT-Small**. Evaluation emphasizes metrics that matter in a screening setting (**sensitivity, specificity, AUC and confusion matrices**), not accuracy alone.

> **Disclaimer.** This is an educational and benchmarking project on a small, low-resolution public dataset. It is **not a diagnostic tool** and must not be used for clinical decisions.

---

## Table of contents

1. [Highlights](#highlights)
2. [Results](#results)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Discussion](#discussion)
6. [Limitations](#limitations)
7. [Ethical considerations](#ethical-considerations)
8. [Repository structure](#repository-structure)
9. [How to run](#how-to-run)
---

## Highlights

- **Three architectures, one protocol.** A custom CNN, ResNet-18 and ViT-Small are trained and evaluated with the same data splits, the same class-weighted loss and the same model-selection rule.
- **Imbalance-aware.** About 27% of the images are malignant. A class-weighted cross-entropy loss is used, and results are reported with sensitivity, specificity, AUC and confusion matrices, because a model that always predicts "benign" already reaches about 73% accuracy.
- **Leakage-free evaluation.** The official MedMNIST train/validation/test split is used as provided. The best epoch is chosen on the validation set, and the test set is evaluated once per model.
- **Transfer learning.** ImageNet-pretrained ResNet-18 and ViT-Small are fine-tuned end to end and compared with a CNN trained from scratch.

---

## Results

All numbers are measured on the **held-out test set (156 images: 42 malignant, 114 normal/benign)**. Malignant is treated as the positive class, so *sensitivity* is the fraction of malignant cases correctly detected.

| Model | Accuracy | AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| Custom CNN (from scratch) | 83.97% | 0.876 | 76.19% | 86.84% |
| ResNet-18 (ImageNet-pretrained) | 87.18% | 0.873 | 66.67% | 94.74% |
| ViT-Small (ImageNet-pretrained) | **89.74%** | **0.935** | **78.57%** | 93.86% |
| *Majority-class baseline (always "benign")* | *73.08%* | *0.500* | *0.00%* | *100.00%* |

### Confusion-matrix counts (test set)

Rows are the true class and columns the predicted class. Malignant is the positive class.

| Model | TP (malignant found) | FN (malignant missed) | FP (false alarms) | TN (benign cleared) | Total errors |
|---|---|---|---|---|---|
| Custom CNN | 32 | 10 | 15 | 99 | 25 |
| ResNet-18 | 28 | 14 | 6 | 108 | 20 |
| ViT-Small | 33 | 9 | 7 | 107 | 16 |

<!-- Add your figures to a "figures/" folder, then uncomment these lines:
![Confusion matrices](figures/confusion_matrices.png)
![Training curves](figures/training_curves.png)
![ROC curves](figures/roc_curves.png)
-->

### Reading the results

- Both pretrained models reach **higher accuracy** than the CNN trained from scratch (+3.2 and +5.8 percentage points).
- **ViT-Small** has the highest accuracy and AUC, and the lowest number of missed malignant cases among the pretrained models (9 of 42).
- **ResNet-18 has the lowest sensitivity** (66.67%), below the CNN's 76.19%. Its higher accuracy comes mainly from fewer false alarms, not from detecting more cancers. Its AUC is essentially equal to the CNN's (0.873 vs 0.876).
- For reference, the official MedMNIST benchmark reports a ResNet-18 at 224 px with about 0.878 accuracy and 0.915 AUC on BreastMNIST, so the numbers here are in the same range as published baselines.

> **Statistical caution.** With 156 test images and only 42 malignant cases, accuracy carries an uncertainty of roughly **±5 percentage points** and sensitivity roughly **±12 points**. The ranking between ResNet-18 and ViT-Small, and the AUC differences between ResNet-18 and the CNN, are **within this uncertainty**. See [Limitations](#limitations).

---

## Dataset

**BreastMNIST** is part of the [MedMNIST v2](https://medmnist.com) benchmark and is derived from the Breast Ultrasound Images (BUSI) dataset.

| Property | Value |
|---|---|
| Task | Binary classification of breast ultrasound images |
| Classes | `0` = malignant, `1` = normal or benign (the two original classes are merged) |
| Images | 780 grayscale ultrasound images, 28×28 pixels |
| Split (provided by MedMNIST) | 546 train / 78 validation / 156 test |
| Class balance | About 27% malignant, 73% normal/benign |

The dataset is loaded with the `medmnist` package:

```python
from medmnist import BreastMNIST, INFO
print(INFO["breastmnist"]["label"])   # {'0': 'malignant', '1': 'normal, benign'}
train_data = BreastMNIST(split="train", download=True, transform=transform)
```

---

## Methodology

### Pipeline

```
BreastMNIST (28x28, grayscale)
   -> preprocessing (resize / 3-channel conversion for pretrained models, normalization)
   -> model (CNN | ResNet-18 | ViT-Small)
   -> class-weighted cross-entropy loss, AdamW
   -> best epoch selected on the validation set (lowest validation loss)
   -> single evaluation on the held-out test set
   -> accuracy, AUC, sensitivity, specificity, confusion matrix
```

### Models

| Model | Description | Initialization |
|---|---|---|
| **Custom CNN** | 3 convolutional blocks (32, 64, 128 filters, 3×3 kernels, ReLU, max-pooling), followed by 2 fully connected layers (512 units, then 2 outputs) with dropout 0.5. Input 28×28×1 | Random (trained from scratch) |
| **ResNet-18** | Torchvision ResNet-18 with the 1000-class head replaced by a dropout layer and a 2-class linear layer. Input 224×224×3 | ImageNet-pretrained, fine-tuned end to end |
| **ViT-Small/16** | Vision Transformer (patch size 16) from `timm`, with a new 2-class head. Input 224×224×3 | ImageNet-pretrained, fine-tuned end to end |

### Preprocessing

- **CNN:** native 28×28 grayscale input, normalized to [-1, 1], with random horizontal flip, rotation (±15°), small translation and scaling, and brightness/contrast jitter applied to the training set only.
- **ResNet-18 and ViT-Small:** images are resized to 224×224 and converted to 3 channels (grayscale replicated across channels), as these models expect. Normalization follows each model's pretraining statistics.
- Validation and test images are **never augmented**.

### Training configuration

| Setting | CNN | ResNet-18 | ViT-Small |
|---|---|---|---|
| Loss | Class-weighted cross-entropy | Class-weighted cross-entropy | Class-weighted cross-entropy |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 1e-3 | 3e-4 | 5e-5 |
| Weight decay | 0.01 | 0.01 | 0.05 |
| Epochs | 100 | 30 | 30 |
| Batch size | 32 | 32 | 32 |
| Model selection | Lowest validation loss | Lowest validation loss | Lowest validation loss |
| Hardware | Google Colab GPU | Google Colab GPU | Google Colab GPU |

**Class weights** are computed from the training label counts as `n_samples / (n_classes * n_samples_in_class)`, so errors on the minority malignant class are penalized more strongly.

### Evaluation protocol

- The official train/validation/test split is used unchanged, with no re-splitting or shuffling across splits.
- The validation set is used **only** for choosing the best epoch. The test set is evaluated **once** per trained model, after all choices were made.
- **Malignant (class 0) is the positive class.**

| Metric | Definition | Why it matters here |
|---|---|---|
| Accuracy | (TP + TN) / all | Familiar, but inflated by the 73% benign majority |
| Sensitivity (recall) | TP / (TP + FN) | Fraction of cancers caught; missed cancers are the costly error |
| Specificity | TN / (TN + FP) | Fraction of benign cases correctly cleared (false-alarm rate = 1 - specificity) |
| AUC | Area under the ROC curve | Ranking quality, independent of the 0.5 decision threshold and of class balance |
| Confusion matrix | Counts of TP, FN, FP, TN | Shows the actual error types behind every other metric |

---

## Discussion

**Pretraining helps accuracy.** Both pretrained models beat the CNN trained from scratch on accuracy, which is consistent with transfer learning being useful when only 546 training images are available.

**Accuracy and sensitivity tell different stories.** ResNet-18 has higher accuracy than the CNN but a *lower* sensitivity (14 missed malignant cases versus 10). Reading accuracy alone would have hidden this, and it is the main reason this project reports sensitivity, specificity and confusion matrices. In a screening context, a missed malignant case is generally the costlier error, so the CNN's behaviour at the default 0.5 threshold is arguably preferable to ResNet-18's despite its lower accuracy.

**ViT-Small is the strongest overall in this experiment.** It has the best AUC (0.935) and the fewest total errors (16 of 156). A likely contributor is its larger-scale pretraining, but this experiment cannot separate the effect of the architecture from the effect of the pretraining data.

**The decision threshold matters.** Sensitivity is measured at the default 0.5 threshold. A high AUC with moderate sensitivity suggests that the threshold could be lowered, with the value chosen **on validation data**, to trade some specificity for more detected malignant cases.

---

## Limitations

- **Small test set.** 156 test images, of which only 42 are malignant. Confidence intervals are wide (roughly ±5 points for accuracy and ±12 points for sensitivity), so small differences between models should not be over-interpreted.
- **Single training run per model.** Results vary between runs: in separate training runs, the sensitivity of ResNet-18 ranged from about 66.7% to 81.0%. Averaging over several seeds would give a more reliable comparison.
- **Low-resolution data.** The original images are 28×28. Upsampling them to 224×224 for the pretrained models adds no new detail, which likely limits what the larger models can exploit.
- **Not a controlled architecture comparison.** The models differ in pretraining, input resolution and training settings, so differences cannot be attributed to architecture alone.
- **No external validation.** All images come from the same source collection. Performance on images from other scanners, hospitals or populations is unknown, and likely to be lower.
- **Possible split leakage.** The MedMNIST split may place images from the same patient in different splits (this should be checked against the dataset documentation), which would make test results optimistic.
- **Merged classes.** Normal and benign images share one label, which simplifies the clinical question.

---

## Ethical considerations

- **Not for clinical use.** The models are research prototypes trained on a small public benchmark and have not been validated on real clinical populations.
- **Error costs are asymmetric.** Missed malignant cases (false negatives) are generally more harmful than false alarms, so sensitivity is reported alongside accuracy.
- **Generalization and fairness are untested.** The dataset has no demographic or device metadata, so performance across patient groups or imaging equipment cannot be assessed.
- **Human oversight.** Any real deployment would require clinical validation, regulatory review and a clinician in the loop.

---

## Repository structure

```
BreastMNIST_Medical_Imaging_Project/
├── Notebooks/
│   ├── BreastMNIST_cnn.ipynb          # custom CNN trained from scratch
│   ├── BreastMNIST_resnet18.ipynb     # pretrained ResNet-18
│   └── BreastMNIST_vit.ipynb          # pretrained ViT-Small
├── figures/                           # confusion matrices, ROC and training curves
├── requirements.txt
└── README.md
```

---

## How to run

### Option 1: Google Colab (recommended, free GPU)

1. Open a notebook from the `Notebooks/` folder in Colab.
2. Select **Runtime > Change runtime type > GPU**.
3. Run all cells from top to bottom. The first cell installs the dependencies.

### Option 2: locally

```bash
git clone https://github.com/faisalkh523/BreastMNIST_Medical_Imaging_Project.git
cd BreastMNIST_Medical_Imaging_Project
python -m venv .venv
.venv\Scripts\activate            # Windows (use: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
jupyter notebook
```

**Suggested `requirements.txt`:**

```
torch
torchvision
timm
medmnist>=3.0
scikit-learn
numpy
matplotlib
jupyter
```

A GPU is strongly recommended for ResNet-18 and ViT-Small at 224×224, and training on a CPU is very slow.

> **Note on the test set.** Run the final test-evaluation cell only once per model, after all training and model-selection decisions are finished. Tuning on the test set would make the reported numbers optimistic.
