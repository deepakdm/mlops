# Wellness Tourism Prediction - MLOps Pipeline

![MLOps](https://img.shields.io/badge/MLOps-Pipeline-blue)
![Python](https://img.shields.io/badge/Python-3.9-green)

## 🎯 Project Overview

End-to-end MLOps pipeline for predicting customer purchases of Wellness Tourism Packages.

## 📊 Best Model: Bagging

| Metric | Score |
|--------|-------|
| Accuracy | 0.9334 |
| Precision | 0.9333 |
| Recall | 0.7044 |
| F1 Score | 0.8029 |
| ROC-AUC | 0.9823 |

## 🔗 Links

- **Dataset**: https://huggingface.co/datasets/deepakdm411/wellness-tourism-prediction-dataset
- **Model**: https://huggingface.co/deepakdm411/wellness-tourism-prediction-model
- **App**: https://huggingface.co/spaces/deepakdm411/wellness-tourism-predictor

## 📈 All Models Tested

| Model             |   Test Accuracy |   Precision |   Recall |   F1 Score |   ROC-AUC |   Training Time (s) |
|:------------------|----------------:|------------:|---------:|-----------:|----------:|--------------------:|
| Decision Tree     |        0.883777 |    0.748031 | 0.597484 |   0.664336 |  0.837789 |            2.09308  |
| Random Forest     |        0.918886 |    0.933962 | 0.622642 |   0.74717  |  0.97365  |            1.64203  |
| AdaBoost          |        0.837772 |    0.658228 | 0.327044 |   0.436975 |  0.829821 |            0.648075 |
| Gradient Boosting |        0.935835 |    0.920635 | 0.72956  |   0.814035 |  0.954966 |            3.43388  |
| XGBoost           |        0.917676 |    0.90991  | 0.63522  |   0.748148 |  0.94399  |            0.253888 |
| Bagging           |        0.933414 |    0.933333 | 0.704403 |   0.802867 |  0.982301 |            1.63008  |

## 🚀 Quick Start

```bash
git clone https://github.com/deepakdm411/wellness-tourism-prediction.git
cd wellness-tourism-prediction
pip install -r requirements.txt
streamlit run deployment/app.py
```

## 🛠️ Technologies

- Scikit-learn, XGBoost
- Hugging Face Hub
- GitHub Actions
- Streamlit, Docker

---
Built with ❤️ using MLOps best practices
