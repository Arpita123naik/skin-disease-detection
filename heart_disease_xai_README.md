# ❤️ Heart Disease Prediction — Neuro-Symbolic Explainable AI (XAI)

> An explainable AI system for heart disease risk prediction that combines neural networks with symbolic reasoning, delivering transparent, clinically interpretable insights with a voice-assisted interface.

---

## 📌 Overview

Heart disease is the leading cause of death globally. Most AI systems predict risk but offer no explanation — making clinicians hesitant to trust them. This project solves that with **Explainable AI (XAI)**:

- **Predicts** heart disease risk from patient clinical data
- **Explains** predictions in human-readable, symbolic form
- **Voice-assisted interface** makes insights accessible to non-technical clinical staff
- Combines **neural network accuracy** with **symbolic reasoning transparency**

---

## 🏗️ System Architecture

```
Patient Clinical Data
        │
        ▼
  Neural Network (Prediction Layer)
        │
        ├──► Risk Score (High / Medium / Low)
        │
  Symbolic Reasoning Layer (Explanation)
        │
        ├──► Rule-based clinical justification
        │    e.g. "High cholesterol + low exercise = high risk"
        │
  Voice-Assisted Output
        │
        └──► Spoken clinical insights for doctors & staff
```

---

## 💡 Key Features

- **Neuro-Symbolic Hybrid** — Neural net for prediction accuracy + symbolic rules for explainability
- **SHAP Values** — Visual explanation of which features drive each prediction
- **Voice Interface** — Text-to-speech output of clinical insights
- **Django Web App** — Clean interface for clinical staff to input patient data and view results
- **AWS Deployment** — Scalable cloud deployment

---

## 📊 Results

| Feature | Detail |
|---------|--------|
| Model | Neural Network + Symbolic Reasoning |
| Explainability | SHAP + Rule-based symbolic output |
| Interface | Django Web App + Voice output |
| Deployment | AWS Cloud |
| Target Users | Clinical staff, doctors, healthcare teams |

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **ML / XAI:** Scikit-learn, SHAP, NumPy, Pandas
- **Web Framework:** Django
- **Voice Output:** pyttsx3 / gTTS
- **Cloud:** AWS EC2
- **Environment:** Jupyter Notebook, VS Code

---

## 📁 Project Structure

```
heart-disease-xai/
│
├── data/
│   └── heart_disease.csv       # Patient clinical dataset
├── models/
│   ├── neural_model.py         # Neural network predictor
│   └── symbolic_rules.py       # Symbolic reasoning engine
├── xai/
│   └── shap_explainer.py       # SHAP explanation module
├── voice/
│   └── voice_output.py         # Voice-assisted output
├── webapp/
│   └── (Django app files)      # Web interface
├── notebooks/
│   └── analysis.ipynb          # Exploratory data analysis
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/arpita-naik/heart-disease-xai.git
cd heart-disease-xai

# Install dependencies
pip install -r requirements.txt

# Run the Django web app
python manage.py runserver

# Or run the notebook
jupyter notebook notebooks/analysis.ipynb
```

---

## 📦 Requirements

```
scikit-learn
shap
numpy
pandas
matplotlib
django
pyttsx3
boto3
```

---

## 📂 Dataset

Uses the Cleveland Heart Disease dataset available on:
- [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

---

## 🌟 Why Explainability Matters

Traditional ML models are "black boxes" — they give predictions without reasons. In healthcare, clinicians need to understand **why** a model predicts high risk before acting on it. This system bridges that gap by:

1. Predicting with neural network accuracy
2. Explaining with symbolic, human-readable rules
3. Delivering insights via voice for accessibility

---

## 👩‍💻 Author

**Arpita Muralidhar Naik**  
MCA 2026 | AI/ML Engineer | Healthcare AI  
📧 naikarpita214@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/arpita-naik-001b69281)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
