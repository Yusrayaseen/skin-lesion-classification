# Skin Lesion Classification

Automated 7-class classification of dermoscopic skin lesion images from the **HAM10000** dataset, comparing a ConvNeXt-Tiny baseline with a **hybrid ConvNeXt-Tiny + ResNet50** architecture.

> **Course:** Deep Learning (AIC-401) — Complex Computing Problem · BS(AI)-6A · Bahria University, Karachi Campus

## Highlights

- **Dataset:** HAM10000 (Skin Cancer MNIST) — 10,015 dermoscopic images across seven lesion classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.
- **Stratified splits:** 70% train / 15% validation / 15% test, organized into class-labeled folders for `ImageFolder`.
- **Imbalance handling:** `WeightedRandomSampler` together with class-weighted cross-entropy loss.
- **Model 1:** ConvNeXt-Tiny baseline.
- **Model 2 (Hybrid):** dual-branch feature extractor combining pretrained ConvNeXt-Tiny and ResNet50, concatenated into a 2,816-dimensional feature vector and passed through a classifier head with LayerNorm and Dropout (~51.35M trainable parameters).
- **Two-stage training:** freeze both backbones and train the classifier head first (higher learning rate), then unfreeze and fine-tune the full network.
- **Mixed-precision training** for efficient convergence on limited GPU resources.
- **Augmentations:** random horizontal/vertical flips, rotation (±15°), and ColorJitter; ImageNet normalization at 224 × 224.

## Results (from the report)

- The final hybrid model achieved **87.76% test accuracy** with a **weighted F1 of ~0.88**.
- Improved handling of minority classes and visually similar lesions (e.g., `mel` vs. `nv`) compared with a single-backbone model.

## Repository Structure

```text
.
├── skin_lesion_classification.ipynb   # Data preparation, both models, training, evaluation and prediction
├── report.pdf                         # Detailed project report
└── README.md
```

## Dataset

The project uses the **HAM10000** dataset (Kaggle: `kmader/skin-cancer-mnist-ham10000`). The dataset is **not** included in this repository. The notebook is written for Kaggle and expects the data at:

```text
/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
└── HAM10000_images_part_2/
```

Update `DATASET_PATH` and `OUTPUT_PATH` near the top of the notebook if you run it outside Kaggle.

## Getting Started

Open `skin_lesion_classification.ipynb` in Kaggle with a GPU (T4 or better) and the HAM10000 dataset attached, then run the cells in order.

```bash
pip install torch torchvision timm scikit-learn pandas numpy matplotlib seaborn pillow tqdm
```

> Large datasets and model weight files (`*.pth`, etc.) are excluded by `.gitignore`.

## Authors

- M. Waqar Azeem
- Mehral Rao
- Al Anood
- **Yusra Yaseen**
- Maira Muqaddas
- Ujala Sharief

**Submitted to:** Miss Reema Qaiser Khan
