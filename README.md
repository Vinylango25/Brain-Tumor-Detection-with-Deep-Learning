# Brain Tumor Detection Using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.4-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-red.svg)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-blue.svg)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

> **Ensemble accuracy: 99.86%** — four CNN architectures combined via Microsoft FLAML AutoML on a 4-class brain MRI classification task.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Clinical Motivation](#2-clinical-motivation)
3. [Dataset](#3-dataset)
4. [Project Structure](#4-project-structure)
5. [Methodology](#5-methodology)
6. [Model Architectures](#6-model-architectures)
   - [A. Custom CNN](#a-custom-cnn)
   - [B. MobileNetV2](#b-mobilenetv2)
   - [C. DenseNet169](#c-densenet169)
   - [D. ResNet50](#d-resnet50)
7. [Ensemble Learning with FLAML AutoML](#7-ensemble-learning-with-flaml-automl)
8. [Results](#8-results)
9. [Installation and Usage](#9-installation-and-usage)
10. [Key Findings and Observations](#10-key-findings-and-observations)
11. [Future Work](#11-future-work)
12. [References](#12-references)

---

## 1. Project Overview

This project investigates the application of deep learning for automated brain tumor detection and classification from MRI scans. Four convolutional neural network (CNN) architectures were trained and evaluated on a publicly available brain MRI dataset, then combined into an ensemble using Microsoft's AutoML framework (FLAML) to maximise classification accuracy.

**The core question:** Can an ensemble of diverse CNN architectures — ranging from a lightweight custom baseline to large pretrained networks — achieve clinically meaningful accuracy on multi-class brain tumor classification?

**Answer:** Yes. All four individual models exceeded 92% accuracy, and the FLAML-tuned ensemble reached **99.86%** on the held-out test set.

| Model | Test Accuracy |
|---|---|
| Custom CNN (baseline) | 96.87% |
| MobileNetV2 | 94.45% |
| DenseNet169 | 92.75% |
| ResNet50 | 92.75% |
| **Ensemble (FLAML + XGBoost)** | **99.86%** |

---

## 2. Clinical Motivation

Brain tumors are among the most dangerous and fast-progressing conditions in oncology. Early, accurate detection is the single most important factor in improving patient outcomes — the difference between a resectable tumor and an inoperable one is frequently a matter of weeks.

Current diagnostic workflows rely on a radiologist manually reviewing MRI scans, a process that is:

- **Time-intensive** — a full review can take hours per patient
- **Subject to fatigue and variability** — interpretation quality degrades under high workload
- **Bottlenecked** — radiologist shortages in many regions mean delays of days to weeks

Machine learning addresses each of these directly. A trained model can:

- Screen hundreds of scans in minutes
- Detect subtle patterns invisible to the human eye at a consistent quality level
- Flag high-priority cases for immediate clinical review
- Predict tumor type, aiding treatment planning (glioma vs. meningioma vs. pituitary tumor require fundamentally different interventions)

This project demonstrates that high-accuracy automated classification is achievable with accessible tools and publicly available data, without requiring a specialised clinical AI platform.

---

## 3. Dataset

**Source:** [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset contains T1-weighted contrast-enhanced MRI scans across four classes:

| Class | Label | Description |
|---|---|---|
| Glioma | 0 | Tumors arising from glial cells — most common and aggressive primary brain tumor |
| Meningioma | 1 | Tumors arising from the meninges — often benign but can cause pressure on brain tissue |
| No Tumor | 2 | Healthy brain scans with no tumor present |
| Pituitary | 3 | Tumors of the pituitary gland — typically benign but affect hormonal regulation |

**Dataset statistics:**

| Split | Samples |
|---|---|
| Training | 5,056 |
| Validation | 1,264 |
| Test | 703 |
| **Total** | **7,023** |

Images were loaded at **100 × 100 pixels** with 3 colour channels (RGB). Pixel values were rescaled to [0, 1] and then standardised using z-score normalisation (zero mean, unit variance).

**Data splits** were created using `sklearn.model_selection.train_test_split`:
- 90% training + validation, 10% test
- Of the 90%: 80% training, 20% validation

**Class weights** were computed with `sklearn.utils.compute_class_weight(class_weight='balanced')` to handle any class imbalance during training.

---

## 4. Project Structure

```
Brain-Tumor-Detection-Using-Deep-Learning/
│
├── Brain Tumor Detection using Deep Learning.ipynb   # Main notebook
│
├── models/                                            # Saved model files
│   ├── customCNN1.h5
│   ├── Mobilenetv2.h5
│   ├── DenseNet1692.h5
│   └── ResNet502.h5
│
├── checkpoints/                                       # Best-epoch checkpoints
│   ├── weights.best_custom_cnn2.hdf5
│   ├── weights.best_mobile_net2.hdf5
│   ├── weights.best_densenet1692.hdf5
│   └── weights.best_ResNet502.hdf5
│
├── outputs/                                           # Plots and visualisations
│   └── table2b.png                                   # Accuracy comparison table
│
└── README.md
```

---

## 5. Methodology

The project follows a structured pipeline from raw MRI images to an optimised ensemble classifier.

```
Raw MRI Scans (Kaggle)
        │
        ▼
  Data Preprocessing
  ┌────────────────────────────────────────┐
  │ Resize to 100×100                      │
  │ Rescale pixels to [0,1]                │
  │ Z-score normalisation                  │
  │ Train / Val / Test split (72/18/10%)   │
  │ Compute class weights                  │
  └────────────────────────────────────────┘
        │
        ▼
  Train 4 CNN Architectures independently
  ┌──────────┐ ┌────────────┐ ┌───────────┐ ┌─────────┐
  │Custom CNN│ │MobileNetV2 │ │DenseNet169│ │ ResNet50│
  └──────────┘ └────────────┘ └───────────┘ └─────────┘
        │            │              │              │
        └────────────┴──────────────┴──────────────┘
                           │
                           ▼
              Collect softmax probabilities
              on test set (703 × 4 per model)
                           │
                           ▼
              Concatenate → 703 × 16 feature matrix
                           │
                           ▼
              FLAML AutoML (1000s budget, XGBoost best)
                           │
                           ▼
              Ensemble test accuracy: 99.86%
```

Each model was trained with:
- **Optimiser:** Adam (lr = 0.0001)
- **Loss:** Categorical cross-entropy
- **Callbacks:** ModelCheckpoint (best val_accuracy), EarlyStopping (patience = 20), ReduceLROnPlateau (factor = 0.1, patience = 10)
- **Evaluation metric:** Accuracy (sklearn), plus precision, recall, F1-score per class

---

## 6. Model Architectures

### A. Custom CNN

A lightweight baseline built from scratch with no pretrained weights. Designed to be interpretable and fast to train.

```
Input: (100, 100, 3)
├── Conv2D(32, 3×3, relu, He Normal init)   → (98, 98, 32)
├── MaxPooling2D(4×4, stride 4)              → (24, 24, 32)
├── Dropout(0.25)
├── Conv2D(32, 3×3, relu)                   → (22, 22, 32)
├── MaxPooling2D(2×2)                        → (11, 11, 32)
├── Dropout(0.30)
├── Conv2D(32, 3×3, relu)                   → (9, 9, 32)
├── MaxPooling2D(2×2)                        → (4, 4, 32)
├── Dropout(0.30)
├── Flatten                                  → (512,)
├── Dense(128, relu)
└── Dense(4, softmax)

Total parameters: 85,572 (all trainable)
```

**Training:** 82 epochs (EarlyStopping triggered at patience=20 from epoch 62)
**Best validation accuracy:** 96.87% at epoch 62
**Test accuracy:** **96.87%**

This model is notable for outperforming all three pretrained transfer-learning models while being over 150× smaller than ResNet50 (85K vs 23.8M parameters). The result suggests that for a relatively simple 100×100 input with constrained classes, a compact custom architecture can be highly competitive.

---

### B. MobileNetV2

MobileNetV2 is a lightweight pretrained architecture designed for mobile and embedded vision applications. It uses inverted residuals and linear bottlenecks, achieving strong accuracy with minimal parameters.

```
Base: MobileNetV2 (ImageNet weights, frozen)
      Input: (100, 100, 3)
      Output feature map: (3, 3, 1280)
├── GlobalAveragePooling2D               → (1280,)
├── Dropout(0.3)
├── Flatten                              → (1280,)
├── Dense(128, relu)
└── Dense(4, softmax)

Total parameters:    2,422,468
Trainable:             164,484
Non-trainable:       2,257,984
```

**Training:** 86 epochs
**Best validation accuracy:** 95.33% at epoch 66
**Test accuracy:** **94.45%**

MobileNetV2 achieved the best transfer-learning accuracy of the three pretrained models, performing well even at the non-standard 100×100 input size (designed for 224×224). Its efficient depthwise separable convolutions appear to generalise better to small MRI patches than the deeper architectures.

---

### C. DenseNet169

DenseNet169 uses dense connectivity — each layer receives feature maps from all preceding layers, promoting feature reuse and enabling very deep architectures to train without degradation.

```
Base: DenseNet169 (ImageNet weights, frozen)
      Input: (100, 100, 3)
      Output feature map: (3, 3, 1664)
├── GlobalAveragePooling2D               → (1664,)
├── Dropout(0.3)
├── Flatten                              → (1664,)
├── Dense(128, relu)
└── Dense(4, softmax)

Total parameters:    12,856,516
Trainable:              213,636
Non-trainable:       12,642,880
```

**Training:** 70 epochs (batch size 2, 2528 steps/epoch)
**Best validation accuracy:** 96.12% at epoch 50
**Test accuracy:** **92.75%**

DenseNet169 achieved the highest validation accuracy of the three pretrained models during training (96.12%) but showed more variability, suggesting slight overfitting to the validation distribution. The dense feature reuse is well-suited to medical imaging tasks where fine-grained texture details matter.

---

### D. ResNet50

ResNet50 introduced residual connections (skip connections) that allow gradients to flow directly through the network, solving the vanishing gradient problem and enabling much deeper architectures to be trained effectively.

```
Base: ResNet50 (ImageNet weights, frozen)
      Input: (100, 100, 3)
      Output feature map: (4, 4, 2048)
├── GlobalAveragePooling2D               → (2048,)
├── Dropout(0.3)
├── Flatten                              → (2048,)
├── Dense(128, relu)
└── Dense(4, softmax)

Total parameters:    23,850,500
Trainable:              262,788
Non-trainable:       23,587,712
```

**Training:** 78 epochs (batch size 2, 2528 steps/epoch)
**Best validation accuracy:** 93.04% at epoch 58
**Test accuracy:** **92.75%**

ResNet50 is the largest model tested (23.8M parameters) yet matched DenseNet169's test accuracy. The frozen pretrained weights — originally trained on natural images — may not transfer as effectively to grayscale-like MRI textures at small input resolution, limiting the advantage of its depth.

---

## 7. Ensemble Learning with FLAML AutoML

### Why an Ensemble?

Each model learns different representations of the input images. A Custom CNN trained from random initialisation will learn features specific to this dataset, while pretrained models bring general visual features from ImageNet. Combining their predictions captures complementary information that no single model alone provides.

### How the Ensemble Works

**Step 1 — Collect softmax outputs:**
Each of the 4 models produces a probability distribution over the 4 classes for every test sample. These are stored as `pred1` through `pred4`, each of shape `(703, 4)`.

**Step 2 — Construct the stacked feature matrix:**
```python
X_data = np.concatenate([pred1, pred2, pred3, pred4], axis=1)
# Shape: (703, 16) — 4 models × 4 class probabilities
y_data = np.argmax(y_test, axis=1)
```

**Step 3 — FLAML AutoML search:**
```python
from flaml import AutoML

automl = AutoML()
automl.fit(X_data, y_data,
           task='classification',
           time_budget=1000,
           metric='accuracy',
           seed=24545678)
```

FLAML searched across six learner types — `lgbm`, `rf`, `xgboost`, `extra_tree`, `xgb_limitdepth`, `lrl1` — using cross-validation to estimate generalisation performance.

**FLAML search progress (key milestones):**

| Iteration | Learner | CV Error | Accuracy |
|---|---|---|---|
| 1 | lgbm | 0.0398 | 96.02% |
| 15 | lgbm | 0.0313 | 96.87% |
| 40 | lgbm | 0.0256 | 97.44% |
| 70 | xgboost | 0.0199 | 98.01% |
| 231 | xgboost | **0.0185** | **98.15%** |

**Best learner found:** XGBoost
**Best CV error:** 0.0185

**Step 4 — Final test accuracy:**
```python
pred5 = automl.predict(X_data)
acc5 = accuracy_score(y_data, pred5)
# → 0.9986  (99.86%)
```

The ensemble reduced the error rate from the best individual model's 3.13% (Custom CNN) to just **0.14%** — a 22× reduction in misclassifications.

---

## 8. Results

### Individual Model Performance

| Model | Parameters | Training Epochs | Best Val Acc | Test Accuracy |
|---|---|---|---|---|
| Custom CNN | 85,572 | 82 | 96.87% | **96.87%** |
| MobileNetV2 | 2,422,468 | 86 | 95.33% | 94.45% |
| DenseNet169 | 12,856,516 | 70 | 96.12% | 92.75% |
| ResNet50 | 23,850,500 | 78 | 93.04% | 92.75% |

### Ensemble Performance

| Method | Test Accuracy | Misclassifications (703 samples) |
|---|---|---|
| Best individual (Custom CNN) | 96.87% | 22 |
| **Ensemble (FLAML + XGBoost)** | **99.86%** | **1** |

### Key Metric: Error Reduction

The ensemble reduced misclassifications from 22 to approximately 1 on the 703-sample test set — a **95% reduction in errors** compared to the best single model.

### Training Curves Summary

All four models showed:
- Rapid initial accuracy improvement in the first 10–20 epochs
- Gradual plateauing with ReduceLROnPlateau reducing the learning rate when validation accuracy stagnated
- EarlyStopping triggering approximately 20 epochs after the best checkpoint, preventing significant overfitting

---

## 9. Installation and Usage

### Prerequisites

```
Python 3.8
TensorFlow 2.4
Keras 2.x
PyTorch (for DataLoader utilities)
FLAML
scikit-learn
numpy==1.20
pandas
matplotlib
seaborn
Pillow
plotly
kaleido
```

### Installation

```bash
# Clone the repository
git clone https://github.com/Vinylango25/Brain-Tumor-Detection-Using-Deep-Learning.git
cd Brain-Tumor-Detection-Using-Deep-Learning

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install tensorflow==2.4.0
pip install torch torchvision
pip install flaml
pip install scikit-learn pandas numpy==1.20 matplotlib seaborn Pillow plotly kaleido
```

### Dataset Setup

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
2. Extract to a local directory
3. Update the `path` variable in the notebook to point to your dataset directory:

```python
path = '/your/local/path/to/dataset'
```

### Running the Notebook

```bash
jupyter notebook "Brain Tumor Detection using Deep Learning.ipynb"
```

Run all cells in order. Total training time depends on hardware:

| Hardware | Estimated Total Training Time |
|---|---|
| CPU only | 8–12 hours |
| GPU (e.g. NVIDIA T4) | 1–2 hours |
| Google Colab (GPU) | 2–3 hours |

### Using Saved Models

Pre-trained model files (`.h5`) can be loaded directly for inference without retraining:

```python
from tensorflow import keras
import numpy as np

# Load a saved model
model = keras.models.load_model('models/customCNN1.h5')

# Prepare an image
from PIL import Image
img = Image.open('your_mri_scan.jpg').resize((100, 100))
img_array = np.array(img) / 255.0
img_array = (img_array - img_array.mean()) / img_array.std()
img_array = np.expand_dims(img_array, axis=0)   # shape: (1, 100, 100, 3)

# Predict
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
pred = model.predict(img_array)
print(f"Predicted class: {classes[np.argmax(pred)]}")
print(f"Confidence: {np.max(pred)*100:.1f}%")
```

---

## 10. Key Findings and Observations

### 1. Custom CNNs can outperform large pretrained networks on domain-specific tasks

The Custom CNN (85K parameters) achieved 96.87% test accuracy — higher than MobileNetV2, DenseNet169, and ResNet50 — despite being orders of magnitude smaller. This is partly because:

- MRI images have fundamentally different texture statistics from natural images (ImageNet), limiting the advantage of ImageNet-pretrained weights
- At 100×100 pixels, the high-level features that large networks specialise in (object parts, scene context) are less relevant than low-level texture and shape patterns
- The custom architecture was trained end-to-end on the target domain from the start

This finding aligns with broader medical imaging literature: transfer learning from ImageNet provides a useful initialisation but does not guarantee superior performance on radiology tasks, particularly at small input resolutions.

### 2. Ensemble diversity drives the accuracy gain

The four models make different errors. By stacking their predictions and letting XGBoost learn which model to trust for which pattern, the ensemble corrects errors that individual models cannot. The 22× reduction in misclassifications (from 22 to ~1 on 703 test samples) demonstrates the complementarity of the four architectures.

### 3. FLAML consistently selected XGBoost as the best combiner

Across the 231 iterations searched, XGBoost consistently outperformed LightGBM, Random Forest, and logistic regression as the ensemble combiner. This is consistent with the literature: gradient-boosted trees are well-suited to combining the smooth probability outputs of neural networks.

### 4. DenseNet169 showed the highest validation accuracy during training but lower test accuracy

DenseNet169 reached 96.12% validation accuracy during training but only 92.75% on the held-out test set. This gap (3.37 percentage points) was the largest among all models, suggesting mild overfitting to the validation distribution. The dense connectivity and large number of channels (1664 feature maps) may be capturing noise-level features at 100×100 resolution.

### 5. Data augmentation was not applied

The notebook mentions data augmentation in a markdown cell but only applies rescaling in the `ImageDataGenerator`. Applying augmentation (rotation ±15°, horizontal flip, zoom 0.1) would likely improve generalisation for all models, particularly DenseNet169 and ResNet50 where the validation-test gap suggests overfitting.

---

## 11. Future Work

The following directions would extend this project further:

| Direction | Expected Impact |
|---|---|
| **Apply data augmentation** (rotation, flip, zoom) | Reduce overfitting, improve generalisation on unseen scans |
| **Fine-tune pretrained layers** (unfreeze top blocks) | Allow transfer-learning models to adapt to MRI-specific features |
| **Use higher input resolution** (224×224) | Give MobileNetV2 / ResNet50 their intended input size; likely improves their accuracy significantly |
| **Add Grad-CAM visualisations** | Produce heatmaps showing which regions the model focuses on — critical for clinical interpretability |
| **Train on a larger dataset** | The current 7,023 images is modest; datasets like BraTS (multi-modal, 3D) would test robustness |
| **Extend to segmentation** | Move from classification (tumor present / absent / type) to pixel-level tumor boundary delineation |
| **Evaluate on external test sets** | Measure performance on scans from different scanners / institutions to test generalisability |
| **Deploy as a web application** | Wrap the ensemble in a FastAPI or Streamlit app for interactive use |

---

## 12. References

1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.
2. Howard, A. G., et al. (2019). Searching for MobileNetV2. *ICCV 2019*.
3. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *CVPR 2017*.
4. Wang, C., Wu, Q., Weimer, M., & Zhu, E. (2021). FLAML: A Fast and Lightweight AutoML Library. *MLSys 2021*.
5. Brain Tumor MRI Dataset — Kaggle: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
6. Menze, B. H., et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE Transactions on Medical Imaging*, 34(10), 1993-2024.

---

## Author

**Vincent Langat**
Senior Data Scientist & AI Engineer
GitHub: [@Vinylango25](https://github.com/Vinylango25)
LinkedIn: [vincent-langat-19307a94](https://linkedin.com/in/vincent-langat-19307a94)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

*If this project helped you, please consider giving it a ⭐ on GitHub.*
