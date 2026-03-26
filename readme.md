# DeepVision — AI-Based Brain Tumor Detection from MRI Images

DeepVision is a deep learning system that automatically classifies brain MRI scans as tumor or no-tumor, generates Grad-CAM heatmaps to explain model decisions, and provides results through an interactive web application built with Streamlit.

---

# Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 89.74% |
| Precision | 95.45% |
| Recall    | 87.50% |
| F1 Score  | 91.30% |
| ROC-AUC   | 94.44% |

---

# Project Structure

```
BRAIN_MRI/
├── app.py                       # Streamlit web application
├── train_model.py               # Full training pipeline
├── predict.py                   # Single image inference
├── gradcam.py                   # Grad-CAM heatmap generation
├── requirements.txt             # Python dependencies
├── models/
│   ├── best_model.keras         # Saved trained model
│   ├── metrics.json             # Evaluation metrics
│   ├── training_curves.png      # Accuracy and loss plots
│   ├── confusion_matrix.png     # Confusion matrix
│   └── roc_curve.png            # ROC curve
└── dataset/
    ├── train/
    │   ├── tumor/
    │   └── no_tumor/
    ├── val/
    │   ├── tumor/
    │   └── no_tumor/
    └── test/
        ├── tumor/
        └── no_tumor/
```

---

# Tech Stack

| Library          | Purpose                              |
|------------------|--------------------------------------|
| TensorFlow/Keras | Model building and training          |
| EfficientNetB0   | Pretrained base model (ImageNet)     |
| OpenCV           | Image processing                     |
| Scikit-learn     | Evaluation metrics and class weights |
| Matplotlib       | Training plots and visualisation     |
| Streamlit        | Web application interface            |
| Kaggle API       |Automated dataset download            |

---

# Getting Started

# Prerequisites

- Python 3.9 or higher
- Kaggle account with API credentials

# 1. Clone the Repository

```bash
git clone https://github.com/yourusername/brain-tumor-detection.git
cd brain-tumor-detection
```

# 2. Create a Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac / Linux
source .venv/bin/activate
```

#. Install Dependencies

```bash
pip install -r requirements.txt
```

# Training the Model

```bash
python train_model.py
```

This will automatically handle the following steps:

- Download the Brain MRI dataset from Kaggle
- Split images into 70% train, 15% validation, and 15% test sets
- Apply data augmentation and EfficientNetB0 preprocessing
- Run Phase 1 training with the base model frozen (15 epochs)
- Run Phase 2 fine-tuning with the top 20 layers unfrozen (30 epochs)
- Save the best model to `models/best_model.keras`
- Generate and save all evaluation plots and metrics

Training takes approximately 30 to 60 minutes depending on hardware.

---

# Running the Web Application

```bash
# Standard
streamlit run app.py

# Windows with virtual environment
.venv\Scripts\streamlit.exe run app.py
```

Open your browser at `http://localhost:8501`, upload a brain MRI image, and the system will return a prediction with confidence score and a Grad-CAM heatmap.

---

# Command Line Prediction

```bash
python predict.py path/to/mri_image.jpg
```

Sample output:

```
Prediction : Tumor Detected
Confidence : 94.20%
Result saved to prediction_result.png
```

---

# Model Architecture

```
Input (224 x 224 x 3)
        |
EfficientNetB0 (pretrained on ImageNet)
        |
GlobalAveragePooling2D
        |
BatchNormalization
        |
Dense (256 units, ReLU)
        |
Dropout (0.5)
        |
Dense (1 unit, Sigmoid)
        |
  Tumor / No Tumor
```

# Two-Phase Training Strategy

| Phase   | Description                        | Learning Rate | Epochs |
|---------|------------------------------------|---------------|--------|
| Phase 1 | Base frozen, head only             | 1e-3          | 15     |
| Phase 2 | Top 20 layers unfrozen, fine-tune  | 1e-5          | 30     |

Callbacks used during training:

- `EarlyStopping` — stops training when val_loss stops improving (patience 5, restores best weights)
- `ReduceLROnPlateau` — reduces learning rate on plateau (factor 0.5, patience 3)
- `ModelCheckpoint` — saves only the best performing checkpoint

---

# Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a spatial heatmap that shows which region of the MRI scan the model focused on when making its prediction. This makes the system interpretable and allows clinicians to verify that the model is attending to anatomically relevant regions rather than noise or image artefacts.

---

# Dataset

- **Source:** Kaggle — Brain MRI Images for Brain Tumor Detection (navoneel)
- **Classes:** Tumor / No Tumor
- **Split:** 70% Train / 15% Validation / 15% Test
- **Preprocessing:** EfficientNetB0 `preprocess_input` normalization, augmentation with rotation, horizontal flip, zoom, and brightness variation

---

# Requirements

```
tensorflow>=2.12.0
opencv-python>=4.7.0
numpy>=1.23.0
matplotlib>=3.7.0
scikit-learn>=1.2.0
streamlit>=1.28.0
kaggle>=1.5.0
Pillow>=9.4.0
scipy
```

---

# Disclaimer

DeepVision is a research prototype developed for academic purposes. It is not a certified medical device and should not be used as a substitute for professional medical diagnosis. All predictions must be reviewed by a qualified clinician.

---

# Future Work

- Multi-class tumor classification (glioma, meningioma, pituitary tumor)
- Validation on multi-hospital and multi-scanner datasets
- Integration with hospital PACS systems
- DICOM image format support
- Uncertainty quantification for low-confidence predictions