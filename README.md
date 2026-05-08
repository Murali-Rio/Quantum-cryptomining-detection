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
