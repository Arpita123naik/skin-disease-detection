# skin-disease-detection
Hybrid EfficientNet + ViT + UNet model for skin disease detection — 90% accuracy
# 🧠 Skin Disease Detection — Hybrid EfficientNet + ViT + UNet

> A deep learning system for automated skin disease detection and segmentation using a hybrid architecture combining EfficientNet, Vision Transformer (ViT), and UNet.

---

## 📌 Overview

Skin diseases affect millions globally, and early detection is critical for effective treatment. This project builds an AI-powered system that can:
- **Classify** skin diseases from dermoscopic images
- **Segment** affected regions to highlight disease boundaries
- Achieve **90% classification accuracy** using a hybrid deep learning approach

---

## 🏗️ Architecture

```
Input Image
    │
    ├──► EfficientNet (feature extraction — global patterns)
    │
    ├──► Vision Transformer / ViT (attention — long-range dependencies)
    │
    └──► UNet (segmentation — pixel-level disease boundary detection)
              │
              └──► Final Classification + Segmentation Map
```

- **EfficientNet** — Extracts high-level visual features efficiently
- **Vision Transformer (ViT)** — Captures global context and attention across image patches
- **UNet** — Produces precise segmentation masks of affected skin regions

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Classification Accuracy | **90%** |
| Architecture | Hybrid EfficientNet + ViT + UNet |
| Task | Multi-class classification + Segmentation |

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Deep Learning:** TensorFlow, Keras
- **Image Processing:** OpenCV, NumPy
- **Visualization:** Matplotlib
- **Environment:** Google Colab, Jupyter Notebook

---

## 📁 Project Structure

```
skin-disease-detection/
│
├── data/                  # Dataset (not included — see below)
├── models/
│   ├── efficientnet.py    # EfficientNet feature extractor
│   ├── vit.py             # Vision Transformer module
│   └── unet.py            # UNet segmentation head
├── notebooks/
│   └── training.ipynb     # Full training pipeline
├── utils/
│   ├── preprocessing.py   # Image preprocessing functions
│   └── metrics.py         # Evaluation metrics
├── results/               # Sample output images
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/arpita-naik/skin-disease-detection.git
cd skin-disease-detection

# Install dependencies
pip install -r requirements.txt

# Run training notebook
jupyter notebook notebooks/training.ipynb
```

---

## 📦 Requirements

```
tensorflow>=2.10
keras
opencv-python
numpy
pandas
matplotlib
scikit-learn
```

---

## 📂 Dataset

This project uses dermoscopic skin disease images. You can use publicly available datasets such as:
- [ISIC Archive](https://www.isic-archive.com/)
- [HAM10000 Dataset](https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection)

---

## 👩‍💻 Author

**Arpita Muralidhar Naik**  
MCA 2026 | AI/ML Engineer | Healthcare AI  
📧 naikarpita214@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/arpita-naik-001b69281)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
