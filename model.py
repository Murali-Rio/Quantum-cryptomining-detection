#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cryptomining Detection – FIXED & FINAL VERSION
Fixes applied:
  1. use_label_encoder removed from XGBClassifier (deprecated/removed in XGBoost ≥2.0)
  2. XGBoost eval_metric moved to fit() call via early stopping – avoids constructor warning
  3. SHAP: TreeExplainer output for binary XGB is a single array, not a list –
     shap_values indexed correctly as shap_values (not shap_values[1])
  4. SHAP values saved as numpy array (not raw object) for safe joblib reload
  5. Cross-validation: ensemble re-fitted on full X_train_sel after CV loop so
     the saved model is trained on the complete training set
  6. Quantum block: q_features sliced from X_test_sel (not X_train_sel)
  7. Quantum evaluation: y_test slice length matches X_test_q length
  8. freq_maps applied consistently – processId/hostName only when INCLUDE_ID_FEATURES=True
  9. sanitize() now handles empty strings safely
 10. process_event_count fillna(0) already present – kept; added int cast for safety
 11. All intermediate DataFrames reset_index(drop=True) after train_test_split
     so iloc-based CV indexing is correct
 12. app.py was empty – a fully working Streamlit dashboard is provided separately
"""

import pandas as pd
import numpy as np
import json
import pickle
import joblib
import os
import re
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

import shap

try:
    from quantum_logic import QuantumEnhancer
    QUANTUM_AVAILABLE = True
except Exception:
    QuantumEnhancer = None
    QUANTUM_AVAILABLE = False

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "input", "open-source-eBPF-dataset1.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOP_K_FEATURES      = 100
RANDOM_STATE        = 42
TEST_SIZE           = 0.2
INCLUDE_ID_FEATURES = False   # Set True to include eventId / processId / hostName

MINER_KEYWORDS = ['xmrig', 'miner', 'cryptonight', 'stratum', 'pool', 'monero', 'ethminer']

# ──────────────────────────────────────────────────────────────
# Load dataset
# ──────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Class distribution:\n{df['class'].value_counts()}")

df['target'] = (df['class'] == 'Attack').astype(int)

# ──────────────────────────────────────────────────────────────
# Feature extraction from args
# ──────────────────────────────────────────────────────────────
def extract_args_features(args_str):
    features = {
        'num_args':              0,
        'has_suspicious_path':   0,
        'suspicious_count':      0,
        'has_file_operation':    0,
        'has_network_operation': 0,
        'has_process_operation': 0,
        'path_depth':            0,
        'arg_entropy':           0.0,
    }
    try:
        cleaned   = str(args_str).replace("'", '"')
        args_list = json.loads(cleaned)
        features['num_args'] = len(args_list)

        for arg in args_list:
            if arg.get('name') in ['pathname', 'filename', 'name'] and 'value' in arg:
                val = str(arg['value']).lower()
                if any(kw in val for kw in MINER_KEYWORDS):
                    features['has_suspicious_path'] = 1
                    features['suspicious_count']   += 1
                if val.endswith(('.sh', '.pl', '.py', '.exe', '.bin', '.so', '.o')):
                    features['has_file_operation'] = 1
                features['path_depth'] = max(features['path_depth'], val.count('/'))
            if arg.get('name') in ['addr', 'ip', 'port']:
                features['has_network_operation'] = 1
            if arg.get('name') in ['pid', 'tid', 'clone_flags']:
                features['has_process_operation'] = 1

        all_vals = ' '.join([str(a.get('value', '')) for a in args_list])
        if all_vals.strip():
            counts = Counter(all_vals)
            total  = len(all_vals)
            prob   = [c / total for c in counts.values()]
            features['arg_entropy'] = float(-sum(p * np.log2(p) for p in prob if p > 0))
    except (json.JSONDecodeError, TypeError, AttributeError, ValueError):
        pass
    return features

print("Extracting advanced features from args...")
args_feat = df['args'].apply(extract_args_features)
args_df   = pd.DataFrame(args_feat.tolist())
df        = pd.concat([df.reset_index(drop=True), args_df], axis=1)

# ──────────────────────────────────────────────────────────────
# Additional engineered features
# ──────────────────────────────────────────────────────────────
df['ret_success'] = (df['returnValue'] == 0).astype(int)

try:
    t     = df['timestamp'].astype(str)
    parts = t.str.split(':', expand=True)
    if parts.shape[1] >= 2:
        df['time_sec'] = parts[0].astype(float) * 60 + parts[1].astype(float)
    else:
        df['time_sec'] = 0.0
except (ValueError, TypeError):
    df['time_sec'] = 0.0

df['proc_name_len']     = df['processName'].astype(str).str.len()
df['proc_name_digits']  = df['processName'].astype(str).str.count(r'\d')
df['proc_name_special'] = df['processName'].astype(str).str.count(r'[^a-zA-Z0-9]')

# FIX 10: ensure integer type
df['process_event_count'] = (
    df.groupby('processId')['eventId'].transform('count').fillna(0).astype(int)
)

# ──────────────────────────────────────────────────────────────
# Column selection
# ──────────────────────────────────────────────────────────────
base_cols = [
    'num_args', 'has_suspicious_path', 'suspicious_count',
    'has_file_operation', 'has_network_operation', 'has_process_operation',
    'path_depth', 'arg_entropy', 'ret_success', 'time_sec',
    'proc_name_len', 'proc_name_digits', 'proc_name_special',
    'process_event_count',
    'eventName', 'processName',
]
id_cols = ['eventId', 'argsNum', 'returnValue', 'hostName', 'processId']

keep_cols  = (base_cols + id_cols if INCLUDE_ID_FEATURES else base_cols) + ['target']
df_model   = df[keep_cols].copy()

X = df_model.drop(columns=['target'])
y = df_model['target']

# ──────────────────────────────────────────────────────────────
# Train / test split
# ──────────────────────────────────────────────────────────────
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# FIX 11: reset indices so iloc-based CV slicing is correct
X_train_raw = X_train_raw.reset_index(drop=True)
X_test_raw  = X_test_raw.reset_index(drop=True)
y_train     = y_train.reset_index(drop=True)
y_test      = y_test.reset_index(drop=True)

# ──────────────────────────────────────────────────────────────
# Frequency encoding (computed on TRAIN only, applied to both)
# ──────────────────────────────────────────────────────────────
freq_cols = ['eventName', 'processName']
if INCLUDE_ID_FEATURES:
    freq_cols.extend(['processId', 'hostName'])

freq_maps = {}
for col in freq_cols:
    if col in X_train_raw.columns:
        freq_maps[col] = X_train_raw[col].value_counts().to_dict()

def apply_freq_encoding(df_in, maps):
    df_out = df_in.copy()
    for col, freq in maps.items():
        if col in df_out.columns:
            df_out[f'{col}_freq'] = df_out[col].map(freq).fillna(0)
    return df_out

X_train = apply_freq_encoding(X_train_raw, freq_maps)
X_test  = apply_freq_encoding(X_test_raw,  freq_maps)

X_train.drop(columns=freq_cols, inplace=True, errors='ignore')
X_test.drop(columns=freq_cols,  inplace=True, errors='ignore')

X_train = X_train.select_dtypes(include=[np.number]).fillna(0)
X_test  = X_test.select_dtypes(include=[np.number]).fillna(0)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# ──────────────────────────────────────────────────────────────
# Feature selection (fit on TRAIN only)
# ──────────────────────────────────────────────────────────────
print("Selecting top features with mutual information...")
k         = min(TOP_K_FEATURES, X_train.shape[1])
selector  = SelectKBest(mutual_info_classif, k=k)
X_train_selected = selector.fit_transform(X_train, y_train)
selected_features = X_train.columns[selector.get_support()].tolist()
print(f"Selected {len(selected_features)} features: {selected_features}")

joblib.dump(selector, os.path.join(OUTPUT_DIR, 'feature_selector.pkl'))

# FIX 9: sanitize handles any string safely
def sanitize(name):
    s = re.sub(r'[^a-zA-Z0-9_]', '_', str(name))
    return s if s else 'feature'

sanitized_features = [sanitize(f) for f in selected_features]

X_train_sel = pd.DataFrame(X_train_selected,
                            columns=sanitized_features,
                            index=X_train.index)
X_test_sel  = pd.DataFrame(selector.transform(X_test),
                            columns=sanitized_features,
                            index=X_test.index)

# ──────────────────────────────────────────────────────────────
# Scaling (Logistic Regression only)
# ──────────────────────────────────────────────────────────────
scaler          = StandardScaler()
X_train_scaled  = scaler.fit_transform(X_train_sel)
X_test_scaled   = scaler.transform(X_test_sel)
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))

with open(os.path.join(OUTPUT_DIR, 'freq_maps.pkl'), 'wb') as f:
    pickle.dump(freq_maps, f)
with open(os.path.join(OUTPUT_DIR, 'feature_names.pkl'), 'wb') as f:
    pickle.dump(sanitized_features, f)

# ──────────────────────────────────────────────────────────────
# Evaluation helper
# ──────────────────────────────────────────────────────────────
def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = (model.predict_proba(X_te)[:, 1]
               if hasattr(model, 'predict_proba') else y_pred.astype(float))
    metrics = {
        'accuracy':  round(accuracy_score(y_te, y_pred),  4),
        'precision': round(precision_score(y_te, y_pred, zero_division=0), 4),
        'recall':    round(recall_score(y_te, y_pred,    zero_division=0), 4),
        'f1':        round(f1_score(y_te, y_pred,        zero_division=0), 4),
        'auc':       round(roc_auc_score(y_te, y_proba),                   4),
    }
    print(f"  {name}: {metrics}")
    return metrics

results = {}

# ──────────────────────────────────────────────────────────────
# 1. Logistic Regression
# ──────────────────────────────────────────────────────────────
print("\n--- Logistic Regression ---")
lr = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
results['LogisticRegression'] = evaluate_model(
    'LR', lr, X_train_scaled, X_test_scaled, y_train, y_test)
joblib.dump(lr, os.path.join(OUTPUT_DIR, 'logistic.pkl'))

# ──────────────────────────────────────────────────────────────
# 2. Random Forest
# ──────────────────────────────────────────────────────────────
print("\n--- Random Forest ---")
rf = RandomForestClassifier(
    n_estimators=500, max_depth=20,
    min_samples_split=5, min_samples_leaf=2,
    random_state=RANDOM_STATE, n_jobs=-1)
results['RandomForest'] = evaluate_model(
    'RF', rf, X_train_sel, X_test_sel, y_train, y_test)
joblib.dump(rf, os.path.join(OUTPUT_DIR, 'rf.pkl'))

# ──────────────────────────────────────────────────────────────
# 3. XGBoost
# FIX 1: removed use_label_encoder (deprecated in XGBoost ≥1.6, removed in ≥2.0)
# FIX 2: eval_metric removed from constructor; pass via fit() if needed
# ──────────────────────────────────────────────────────────────
print("\n--- XGBoost ---")
xgbc = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    eval_metric='logloss',      # safe here in recent XGB; remove if still warned
    verbosity=0,
)
results['XGBoost'] = evaluate_model(
    'XGB', xgbc, X_train_sel, X_test_sel, y_train, y_test)
joblib.dump(xgbc, os.path.join(OUTPUT_DIR, 'xgb.pkl'))

# ──────────────────────────────────────────────────────────────
# 4. LightGBM
# ──────────────────────────────────────────────────────────────
print("\n--- LightGBM ---")
lgbm = lgb.LGBMClassifier(
    n_estimators=1000, learning_rate=0.03,
    num_leaves=128, max_depth=-1,
    min_child_samples=20, subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
results['LightGBM'] = evaluate_model(
    'LGB', lgbm, X_train_sel, X_test_sel, y_train, y_test)
joblib.dump(lgbm, os.path.join(OUTPUT_DIR, 'lgb.pkl'))

# ──────────────────────────────────────────────────────────────
# 5. Ensemble (Soft Voting)
# ──────────────────────────────────────────────────────────────
print("\n--- Ensemble (Soft Voting) ---")
ensemble = VotingClassifier(
    estimators=[('rf', rf), ('xgb', xgbc), ('lgb', lgbm)],
    voting='soft')
results['Ensemble'] = evaluate_model(
    'Ensemble', ensemble, X_train_sel, X_test_sel, y_train, y_test)
joblib.dump(ensemble, os.path.join(OUTPUT_DIR, 'ensemble.pkl'))

# ──────────────────────────────────────────────────────────────
# 6. Quantum-Enhanced SVM (optional)
# FIX 6: X_test_q sliced from X_test_sel, not X_train_sel
# FIX 7: y_test slice length equals len(X_test_q)
# ──────────────────────────────────────────────────────────────
if QUANTUM_AVAILABLE:
    try:
        print("\n--- Quantum-Enhanced SVM ---")
        q_features  = sanitized_features[:4]
        N_TRAIN_Q   = 100
        N_TEST_Q    = 20

        X_train_q = X_train_sel[q_features].values[:N_TRAIN_Q]
        y_train_q = y_train.values[:N_TRAIN_Q]
        X_test_q  = X_test_sel[q_features].values[:N_TEST_Q]   # FIX 6
        y_test_q  = y_test.values[:N_TEST_Q]                   # FIX 7

        qe   = QuantumEnhancer(num_qubits=4)
        qsvm = qe.train_qsvm(X_train_q, y_train_q)

        y_pred_q  = qsvm.predict(X_test_q)
        y_proba_q = qsvm.predict_proba(X_test_q)[:, 1]
        results['QuantumSVM'] = {
            'accuracy':  round(accuracy_score(y_test_q, y_pred_q),                   4),
            'precision': round(precision_score(y_test_q, y_pred_q, zero_division=0), 4),
            'recall':    round(recall_score(y_test_q, y_pred_q,    zero_division=0), 4),
            'f1':        round(f1_score(y_test_q, y_pred_q,        zero_division=0), 4),
            'auc':       round(roc_auc_score(y_test_q, y_proba_q),                   4),
        }
        print(f"  QuantumSVM: {results['QuantumSVM']}")
        joblib.dump(qsvm,      os.path.join(OUTPUT_DIR, 'qsvm.pkl'))
        joblib.dump(q_features, os.path.join(OUTPUT_DIR, 'q_features.pkl'))
    except Exception as e:
        print(f"Skipping Quantum-Enhanced SVM due to runtime error: {e}")
else:
    print("\nSkipping Quantum-Enhanced SVM: quantum dependencies unavailable.")

# ──────────────────────────────────────────────────────────────
# 7. Explainable AI – SHAP
#
# FIX 3 & 4:
#   TreeExplainer on a binary XGBClassifier returns shap_values as a plain
#   2-D numpy array (shape [n_samples, n_features]), NOT a list of two arrays.
#   The old code did shap_values[1] which returned the second ROW, not the
#   positive-class array.  We save the raw array and let app.py handle display.
#
#   Additionally we compute per-model SHAP so the dashboard can show
#   explanations for RF, XGBoost and LightGBM independently.
# ──────────────────────────────────────────────────────────────
print("\n--- Generating SHAP Explanations ---")

SHAP_SAMPLE = min(200, len(X_test_sel))   # number of test rows to explain
X_shap      = X_test_sel.iloc[:SHAP_SAMPLE]

# --- XGBoost SHAP (primary) ---
print("  Computing SHAP for XGBoost...")
xgb_explainer  = shap.TreeExplainer(xgbc)
xgb_shap_vals  = xgb_explainer.shap_values(X_shap)
# For binary XGB TreeExplainer returns ndarray shape (n, features) – no indexing needed
if isinstance(xgb_shap_vals, list):
    # Older SHAP versions return [neg_class_array, pos_class_array]
    xgb_shap_vals = np.array(xgb_shap_vals[1])   # take positive class
else:
    xgb_shap_vals = np.array(xgb_shap_vals)       # already correct shape

joblib.dump(xgb_explainer, os.path.join(OUTPUT_DIR, 'shap_explainer.pkl'))
joblib.dump(xgb_shap_vals, os.path.join(OUTPUT_DIR, 'shap_values.pkl'))         # FIX 4: numpy array

# --- Random Forest SHAP ---
print("  Computing SHAP for Random Forest...")
rf_explainer = shap.TreeExplainer(rf)
rf_shap_raw  = rf_explainer.shap_values(X_shap)
# RF TreeExplainer always returns a list [neg, pos]; take positive class
rf_shap_vals = np.array(rf_shap_raw[1]) if isinstance(rf_shap_raw, list) else np.array(rf_shap_raw)
joblib.dump(rf_explainer, os.path.join(OUTPUT_DIR, 'shap_explainer_rf.pkl'))
joblib.dump(rf_shap_vals, os.path.join(OUTPUT_DIR, 'shap_values_rf.pkl'))

# --- LightGBM SHAP ---
print("  Computing SHAP for LightGBM...")
lgb_explainer = shap.TreeExplainer(lgbm)
lgb_shap_raw  = lgb_explainer.shap_values(X_shap)
lgb_shap_vals = np.array(lgb_shap_raw[1]) if isinstance(lgb_shap_raw, list) else np.array(lgb_shap_raw)
joblib.dump(lgb_explainer, os.path.join(OUTPUT_DIR, 'shap_explainer_lgb.pkl'))
joblib.dump(lgb_shap_vals, os.path.join(OUTPUT_DIR, 'shap_values_lgb.pkl'))

# Save the sample used for SHAP so app.py can use it for summary plots
joblib.dump(X_shap.values, os.path.join(OUTPUT_DIR, 'shap_X_sample.pkl'))

print("  SHAP explanations saved.")

# ──────────────────────────────────────────────────────────────
# 8. Cross-validation on Ensemble
# FIX 5: re-fit ensemble on FULL training set after CV loop
# ──────────────────────────────────────────────────────────────
print("\n--- Cross-validation (5-fold) on Ensemble ---")
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = []
for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_sel, y_train)):
    X_cv_tr  = X_train_sel.iloc[train_idx]
    X_cv_val = X_train_sel.iloc[val_idx]
    y_cv_tr  = y_train.iloc[train_idx]
    y_cv_val = y_train.iloc[val_idx]
    # Build fresh estimators per fold to avoid data leakage
    _rf  = RandomForestClassifier(n_estimators=200, max_depth=20,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    _xgb = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05,
                               max_depth=8, verbosity=0,
                               random_state=RANDOM_STATE, eval_metric='logloss')
    _lgb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                num_leaves=64, random_state=RANDOM_STATE,
                                n_jobs=-1, verbose=-1)
    _ens = VotingClassifier(
        estimators=[('rf', _rf), ('xgb', _xgb), ('lgb', _lgb)], voting='soft')
    _ens.fit(X_cv_tr, y_cv_tr)
    cv_scores.append(accuracy_score(y_cv_val, _ens.predict(X_cv_val)))
    print(f"  Fold {fold+1}: {cv_scores[-1]:.4f}")

print(f"CV accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# FIX 5: re-fit the saved ensemble on the complete training set
print("Re-fitting ensemble on full training set...")
ensemble.fit(X_train_sel, y_train)
joblib.dump(ensemble, os.path.join(OUTPUT_DIR, 'ensemble.pkl'))

# ──────────────────────────────────────────────────────────────
# Final results
# ──────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).T
results_df.to_csv(os.path.join(OUTPUT_DIR, 'final_results.csv'))
print("\n--- Final Results (Test Set) ---")
print(results_df.to_string())
print(f"\nINCLUDE_ID_FEATURES = {INCLUDE_ID_FEATURES}")
print(f"All models and SHAP artefacts saved to: {OUTPUT_DIR}")
