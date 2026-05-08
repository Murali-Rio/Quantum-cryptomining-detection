# Cryptomining Detection Dashboard

This project trains machine learning models to detect cryptomining behavior from syscall/eBPF events, then serves predictions in a Streamlit dashboard.

## What is included

- `model.py`: training pipeline and artifact generation
- `app.py`: Streamlit UI for single/batch prediction and model insights
- `models/`: saved models and preprocessing artifacts
- `input/open-source-eBPF-dataset1.csv`: input dataset for training

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train models

```bash
python model.py
```

This creates required artifacts in `models/`, such as:

- `feature_selector.pkl`
- `scaler.pkl`
- `freq_maps.pkl`
- `feature_names.pkl`
- model files (`logistic.pkl`, `rf.pkl`, `xgb.pkl`, `lgb.pkl`, `ensemble.pkl`)

If quantum dependencies are available, quantum artifacts are also generated (`qsvm.pkl`, `q_features.pkl`).

## Run dashboard

```bash
streamlit run app.py
```

## Batch prediction CSV requirements

Your CSV must include at least:

- `processId`
- `eventId`
- `args`
- `timestamp`
- `processName`
- `returnValue`

## Notes

- If the app shows "Missing trained artifacts", run `python model.py` first.
- The quantum model appears in the UI only when quantum artifacts exist.

- # Quantum-Enhanced Explainable AI for Cryptomining Detection in Cloud Environment

## Overview

This project presents a Quantum-Enhanced Explainable AI framework for detecting cryptomining malware in cloud environments using Machine Learning and behavioral runtime analysis. The system identifies unauthorized cryptocurrency mining activities by analyzing system call logs, process behavior, file access patterns, CPU usage, network activity, and suspicious execution behavior.

The framework integrates Machine Learning models, Quantum Enhancement, and Explainable AI techniques to provide accurate and transparent malware detection. A Streamlit dashboard is used for real-time monitoring, manual prediction, and batch CSV analysis.

---

## Features

- Cryptomining malware detection
- Cloud workload monitoring
- Runtime behavioral analysis
- System call analysis
- Quantum-enhanced feature processing
- Explainable AI prediction analysis
- Real-time monitoring dashboard
- Batch CSV prediction support
- Probability score generation
- Visualization and alert system

---

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- XGBoost
- LightGBM
- Pandas
- NumPy
- SHAP
- QuantumEnhancer

---

## Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Ensemble Voting

---

## Explainable AI

The project uses Explainable AI techniques such as SHAP to explain prediction results and identify the most important features responsible for malicious classification.

---

## Quantum Enhancement

A Quantum Enhancement module is integrated to improve feature representation and optimize prediction performance for complex behavioral patterns.

---
