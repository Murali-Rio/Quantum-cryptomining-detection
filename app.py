# app.py
import streamlit as st
import pandas as pd
import numpy as np
import json
import ast
import os
import pickle
import joblib
import re
from collections import Counter
from sklearn.feature_selection import SelectKBest
import matplotlib.pyplot as plt
from fpdf import FPDF
try:
    from quantum_logic import QuantumEnhancer
    QUANTUM_AVAILABLE = True
except Exception:
    QuantumEnhancer = None
    QUANTUM_AVAILABLE = False

# ------------------------------
# Page config
# ------------------------------
st.set_page_config(page_title="Cryptomining Detector", layout="wide")
st.title("🛡️ Cryptomining Detection Dashboard")
st.markdown("Predict whether syscall events are **Attack** (cryptominer) or **Normal** using trained ML models.")

# ------------------------------
# Load artifacts (cached)
# ------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def log_warning(context, err):
    """Centralized warning logger for non-fatal issues."""
    st.warning(f"{context}: {err}")

@st.cache_resource
def load_base_artifacts():
    """Load smaller shared artifacts that are used everywhere."""
    artifacts = {}
    try:
        # Preprocessing objects
        artifacts['selector'] = joblib.load(os.path.join(MODEL_DIR, "feature_selector.pkl"))
        artifacts['scaler'] = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        with open(os.path.join(MODEL_DIR, "freq_maps.pkl"), 'rb') as f:
            artifacts['freq_maps'] = pickle.load(f)
        
        # Metadata
        artifacts['full_features'] = artifacts['selector'].feature_names_in_.tolist()
        artifacts['feature_names'] = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        
        q_features_path = os.path.join(MODEL_DIR, "q_features.pkl")
        if os.path.exists(q_features_path):
            artifacts['q_features'] = joblib.load(q_features_path)
    except Exception as e:
        st.error(f"Error loading base artifacts: {e}")
    return artifacts

@st.cache_resource
def get_shap_module():
    import shap
    return shap

@st.cache_resource
def load_global_shap_values():
    shap_values_path = os.path.join(MODEL_DIR, "shap_values.pkl")
    if not os.path.exists(shap_values_path):
        return None
    return joblib.load(shap_values_path)

@st.cache_resource
def get_model(model_name):
    """Lazy load only the requested model to save RAM."""
    model_obj = None

    file_map = {
        "Logistic Regression": "logistic.pkl",
        "Random Forest": "rf.pkl",
        "XGBoost": "xgb.pkl",
        "LightGBM": "lgb.pkl",
        "Ensemble (soft voting)": "ensemble.pkl",
        "Quantum SVM": "qsvm.pkl"
    }
    
    filename = file_map.get(model_name)
    if filename:
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            # Use mmap_mode='r' for RF and Ensemble (large files)
            mmap = 'r' if filename in ["rf.pkl", "ensemble.pkl"] else None
            model_obj = joblib.load(path, mmap_mode=mmap)
    return model_obj

@st.cache_resource
def get_explainer(model_name):
    """Load explainer only when user requests explanation."""
    try:
        model_obj = get_model(model_name)
        if model_obj is None:
            return None
        if model_name == "Logistic Regression":
            _artifacts = load_base_artifacts()
            dummy_data = np.zeros((1, len(_artifacts['feature_names'])))
            shap = get_shap_module()
            return shap.LinearExplainer(model_obj, dummy_data)
        if model_name == "Quantum SVM":
            return None
        explainer_path = os.path.join(MODEL_DIR, "shap_explainer.pkl")
        if os.path.exists(explainer_path):
            return joblib.load(explainer_path)
    except Exception as e:
        log_warning("Explainer setup warning", e)
    return None

artifacts = load_base_artifacts()
required_artifacts = ['selector', 'scaler', 'freq_maps', 'full_features', 'feature_names']
missing_artifacts = [k for k in required_artifacts if k not in artifacts]
if missing_artifacts:
    st.error(
        "Missing trained artifacts: "
        f"{', '.join(missing_artifacts)}. Run `python model.py` first."
    )
    st.stop()

# ------------------------------
# Feature extraction helpers (must match training)
# ------------------------------
MINER_KEYWORDS = ['xmrig', 'miner', 'cryptonight', 'stratum', 'pool', 'monero', 'ethminer']
SUSPICIOUS_EXTS = ['.sh', '.pl', '.py', '.exe', '.bin', '.so', '.o', '.out', '.run']

def parse_args_list(args_str):
    """Parse args payload from multiple common formats."""
    if args_str is None or (isinstance(args_str, float) and np.isnan(args_str)):
        return []

    raw = str(args_str).strip()
    if not raw:
        return []

    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        pass

    try:
        parsed = json.loads(raw.replace("'", '"'))
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        pass

    parsed = ast.literal_eval(raw)
    return parsed if isinstance(parsed, list) else []

def extract_args_features(args_str, show_warning=False):
    """
    Extract features from the args JSON. 
    STRICTLY MATCHES model.py logic to ensure tree models work correctly.
    """
    features = {
        'num_args': 0,
        'has_suspicious_path': 0,
        'suspicious_count': 0,
        'has_file_operation': 0,
        'has_network_operation': 0,
        'has_process_operation': 0,
        'path_depth': 0,
        'arg_entropy': 0,
        # Helper metrics for user visibility (not used by model unless in full_features)
        'num_file_args': 0,
        'num_network_args': 0,
        'num_process_args': 0,
        'max_path_depth': 0,
        'avg_path_depth': 0,
        'unique_extensions': 0,
        'extensions_str': '',
    }
    try:
        args_list = parse_args_list(args_str)
        features['num_args'] = len(args_list)

        path_depths = []
        extensions = []
        for arg in args_list:
            if arg.get('name') in ['pathname', 'filename', 'name'] and 'value' in arg:
                val = str(arg['value']).lower()
                features['num_file_args'] += 1
                
                # Attack indicators
                if any(kw in val for kw in MINER_KEYWORDS):
                    features['has_suspicious_path'] = 1
                    features['suspicious_count'] += 1
                
                # File ops
                if val.endswith(('.sh', '.pl', '.py', '.exe', '.bin', '.so', '.o')):
                    features['has_file_operation'] = 1
                
                # Path depth (MAX logic to match training)
                depth = val.count('/')
                features['path_depth'] = max(features['path_depth'], depth)
                features['max_path_depth'] = max(features['max_path_depth'], depth)
                path_depths.append(depth)
                
                for ext in SUSPICIOUS_EXTS:
                    if val.endswith(ext):
                        extensions.append(ext)

            if arg.get('name') in ['addr', 'ip', 'port']:
                features['has_network_operation'] = 1
                features['num_network_args'] += 1
            if arg.get('name') in ['pid', 'tid', 'clone_flags']:
                features['has_process_operation'] = 1
                features['num_process_args'] += 1

        if path_depths:
            features['avg_path_depth'] = np.mean(path_depths)
        if extensions:
            features['unique_extensions'] = len(set(extensions))
            features['extensions_str'] = ' '.join(sorted(set(extensions)))

        all_vals = ' '.join([str(a.get('value', '')) for a in args_list])
        if all_vals:
            prob = [float(c)/len(all_vals) for c in Counter(all_vals).values()]
            features['arg_entropy'] = -sum(p * np.log2(p) for p in prob)
    except (json.JSONDecodeError, TypeError, AttributeError, ValueError, SyntaxError) as e:
        if show_warning:
            log_warning("Failed to parse args JSON", e)
    return features

def preprocess_row(row, freq_maps, process_event_counts=None, show_parse_warning=False):
    """
    Convert a raw row (pandas Series) into a feature vector ready for the selector.
    If process_event_counts is provided, use it for process_event_count lookup.
    Otherwise, use row value (single prediction path).
    """
    # --- Extract args features ---
    args_feats = extract_args_features(row.get('args', ''), show_warning=show_parse_warning)
    
    # --- Time feature ---
    try:
        t = str(row.get('timestamp', '0:0'))
        parts = t.split(':')
        if len(parts) >= 2:
            minutes = float(parts[0])
            seconds = float(parts[1])
            time_sec = minutes * 60 + seconds
        else:
            time_sec = 0
    except (ValueError, TypeError, IndexError):
        time_sec = 0

    # --- Process name features ---
    proc_name = str(row.get('processName', ''))
    proc_name_len = len(proc_name)
    proc_name_digits = sum(c.isdigit() for c in proc_name)
    proc_name_special = sum(not c.isalnum() for c in proc_name)
    proc_name_upper = sum(c.isupper() for c in proc_name)

    # --- Return value success ---
    ret_success = 1 if row.get('returnValue', 0) == 0 else 0

    # --- process_event_count ---
    if process_event_counts is not None and row.name in process_event_counts.index:
        proc_event_count = process_event_counts.loc[row.name]
    else:
        proc_event_count = row.get('process_event_count', 1)

    # --- Assemble all raw + derived features (the ones that existed before frequency encoding) ---
    data = {
        'eventId': row.get('eventId', 0),
        'argsNum': row.get('argsNum', args_feats['num_args']),
        'returnValue': row.get('returnValue', 0),
        'num_args': args_feats['num_args'],
        'has_suspicious_path': args_feats['has_suspicious_path'],
        'suspicious_count': args_feats['suspicious_count'],
        'has_file_operation': args_feats['has_file_operation'],
        'has_network_operation': args_feats['has_network_operation'],
        'has_process_operation': args_feats['has_process_operation'],
        'path_depth': args_feats['path_depth'],
        'arg_entropy': args_feats['arg_entropy'],
        'ret_success': ret_success,
        'time_sec': time_sec,
        'proc_name_len': proc_name_len,
        'proc_name_digits': proc_name_digits,
        'proc_name_special': proc_name_special,
        'proc_name_upper': proc_name_upper,
        'num_file_args': args_feats['num_file_args'],
        'num_network_args': args_feats['num_network_args'],
        'num_process_args': args_feats['num_process_args'],
        'max_path_depth': args_feats['max_path_depth'],
        'avg_path_depth': args_feats['avg_path_depth'],
        'unique_extensions': args_feats['unique_extensions'],
        'process_event_count': proc_event_count,
        # Original categoricals (will be frequency-encoded then dropped)
        'eventName': row.get('eventName', ''),
        'processName': row.get('processName', ''),
        'hostName': row.get('hostName', ''),
        'processId': row.get('processId', 0),
        'extensions_str': args_feats['extensions_str'],
    }
    
    # --- Apply frequency encoding using saved freq_maps ---
    for col, freq_map in freq_maps.items():
        # IMPORTANT: Use the actual data key for lookup
        val = data.get(col, row.get(col, 0))
        data[f'{col}_freq'] = freq_map.get(val, 0)
    
    # --- Create a DataFrame with exactly the columns expected by the selector, in the right order ---
    df_row = pd.DataFrame([data])
    
    # Ensure all expected columns exist (fill missing with 0)
    expected_cols = artifacts['full_features']
    for col in expected_cols:
        if col not in df_row.columns:
            df_row[col] = 0
    
    # Reorder to match selector's feature_names_in_
    df_row = df_row[expected_cols]
    
    return df_row

def create_pdf(df, title="Cryptomining Detection Report", subtitle="Analysis Prediction Results"):
    """Generate a styled PDF report for various dataframes."""
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_fill_color(41, 128, 185) # Elegant Blue
    pdf.rect(0, 0, 210, 40, 'F')
    
    pdf.set_font("helvetica", "B", 20)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 20, title, border=0, align='C', new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("helvetica", "I", 11)
    pdf.cell(0, 10, subtitle, border=0, align='C', new_x="LMARGIN", new_y="NEXT")
    
    pdf.ln(20)
    pdf.set_text_color(0, 0, 0)
    
    # Table header
    pdf.set_font("helvetica", "B", 10)
    pdf.set_fill_color(230, 230, 230)
    cols = df.columns.tolist()
    # Dynamic column width
    max_w = 190
    col_width = max_w / len(cols)
    
    for col in cols:
        pdf.cell(col_width, 10, col.replace('_', ' ').title(), border=1, fill=True, align='C')
    pdf.ln()
    
    # Table rows
    pdf.set_font("helvetica", "", 9)
    for i, row in df.reset_index(drop=True).iterrows():
        # Zebra striping
        if i % 2 == 1:
            pdf.set_fill_color(249, 249, 249)
        else:
            pdf.set_fill_color(255, 255, 255)
            
        for col in cols:
            val = str(row[col])
            # Truncate long strings for PDF
            if len(val) > 40:
                val = val[:37] + "..."
                
            # Highlight attacks or high probabilities
            pdf.set_text_color(44, 62, 80) # Default Dark Blue/Gray
            pdf.set_font("helvetica", "", 9)
            
            if col == 'prediction' and val == 'Attack':
                pdf.set_text_color(192, 57, 43) # Soft Red
                pdf.set_font("helvetica", "B", 9)
            elif (col.startswith('probability') or col == 'importance' or col == 'impact') and ('error' not in val.lower()):
                try:
                    if float(val) > 0.5:
                        pdf.set_font("helvetica", "B", 9)
                except ValueError:
                    pass
                
            pdf.cell(col_width, 10, val, border=1, fill=True, align='C')
        pdf.ln()
    
    # Footer
    pdf.set_y(-30)
    pdf.set_font("helvetica", "I", 8)
    pdf.set_text_color(127, 140, 141)
    pdf.cell(0, 10, f"Generated by Cryptomining Detector AI Dashboard | {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", align='C')
    
    return bytes(pdf.output())

def render_pdf_download(df, title, subtitle, filename, key_prefix):
    """Generate PDF only on demand to avoid rerun overhead."""
    cache_key = f"{key_prefix}_pdf_bytes"
    if st.button("Prepare PDF", key=f"{key_prefix}_prepare_pdf"):
        try:
            st.session_state[cache_key] = create_pdf(df, title, subtitle)
        except Exception as pdf_err:
            st.error(f"Could not generate PDF: {pdf_err}")
            st.session_state.pop(cache_key, None)
    if cache_key in st.session_state:
        st.download_button(
            "📄 Download PDF",
            st.session_state[cache_key],
            filename,
            "application/pdf",
            key=f"{key_prefix}_download_pdf"
        )

# ------------------------------
# Sidebar: model selection
# ------------------------------
available_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Ensemble (soft voting)"
]

model_choice = st.sidebar.selectbox("Choose a model", available_models)

# Lazy Load the selected model
with st.sidebar:
    with st.spinner(f"Loading {model_choice}..."):
        model = get_model(model_choice)

# ------------------------------
# Tabs
# ------------------------------
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📁 Batch Prediction", "📊 Insights"])

# ---------- Single Prediction ----------
with tab1:
    st.header("Enter syscall event details")
    
    # Preset selection to help user see attacks
    preset = st.selectbox("Quick Presets (Auto-fill)", ["Manual Entry", "Known Cryptominer (XMRig)", "Standard Bash Operation"])
    
    col1, col2 = st.columns(2)
    
    # Logic for presets
    default_vals = {
        "processName": "bash", "eventName": "openat", "eventId": 257, "argsNum": 4, "returnValue": 0, 
        "args": "[{'name': 'pathname', 'value': '/etc/passwd'}]", "timestamp": "29:07.8", "process_event_count": 1, "processId": 1234
    }
    if preset == "Known Cryptominer (XMRig)":
        default_vals.update({
            "processName": "xmrig", "eventName": "connect", "eventId": 42, "argsNum": 3, "returnValue": 0,
            "args": "[{'name': 'addr', 'value': 'stratum+tcp://pool.supportxmr.com:443'}]", "timestamp": "45:12.0", "process_event_count": 1200, "processId": 9999
        })
    elif preset == "Standard Bash Operation":
        default_vals.update({
            "processName": "ls", "eventName": "getdents64", "eventId": 217, "argsNum": 3, "returnValue": 0,
            "args": "[{'name': 'pathname', 'value': '/usr/bin'}]", "timestamp": "10:05.2", "process_event_count": 5, "processId": 500
        })

    with col1:
        processorId = st.number_input("processorId", value=1, format="%d")
        processId = st.number_input("processId", value=default_vals["processId"], format="%d")
        threadId = st.number_input("threadId", value=default_vals["processId"], format="%d")
        parentProcessId = st.number_input("parentProcessId", value=1000, format="%d")
        hostProcessId = st.number_input("hostProcessId", value=default_vals["processId"], format="%d")
        hostThreadId = st.number_input("hostThreadId", value=default_vals["processId"], format="%d")
        hostParentProcessId = st.number_input("hostParentProcessId", value=1000, format="%d")
        userId = st.number_input("userId", value=1000, format="%d")
        mountNamespace = st.number_input("mountNamespace", value=4026531840, format="%d")
        pidNamespace = st.number_input("pidNamespace", value=4026531836, format="%d")
        processName = st.text_input("processName", value=default_vals["processName"])
        hostName = st.text_input("hostName", value="kali")
        containerId = st.text_input("containerId", value="")
    with col2:
        eventId = st.number_input("eventId", value=default_vals["eventId"], format="%d")
        eventName = st.text_input("eventName", value=default_vals["eventName"])
        argsNum = st.number_input("argsNum", value=default_vals["argsNum"], format="%d")
        returnValue = st.number_input("returnValue", value=default_vals["returnValue"], format="%d")
        args = st.text_area("args (JSON format)", value=default_vals["args"])
        timestamp = st.text_input("timestamp", value=default_vals["timestamp"])
        process_event_count = st.number_input("process_event_count (events for this PID)", value=default_vals["process_event_count"], format="%d")

    if st.button("Predict", key="single"):
        # Miner Simulation shortcut for testing
        if processName.lower() in MINER_KEYWORDS or "xmrig" in args.lower():
            st.info("💡 Hint: Miner keywords detected. If models still show 'Normal', increase 'process_event_count' above 500.")
        # Build raw row Series
        raw_row = pd.Series({
            'processorId': processorId,
            'processId': processId,
            'threadId': threadId,
            'parentProcessId': parentProcessId,
            'hostProcessId': hostProcessId,
            'hostThreadId': hostThreadId,
            'hostParentProcessId': hostParentProcessId,
            'userId': userId,
            'mountNamespace': mountNamespace,
            'pidNamespace': pidNamespace,
            'processName': processName,
            'hostName': hostName,
            'containerId': containerId,
            'eventId': eventId,
            'eventName': eventName,
            'argsNum': argsNum,
            'returnValue': returnValue,
            'args': args,
            'timestamp': timestamp,
            'process_event_count': process_event_count
        })

        try:
            # Preprocess
            features_df = preprocess_row(
                raw_row,
                artifacts['freq_maps'],
                show_parse_warning=True
            )

            # --- PREDICTION LOGIC ---
            if model_choice == "Quantum SVM":
                # Use only quantum-specific features
                q_feats = artifacts['q_features']
                X_selected_input = features_df[q_feats].values
                pred = model.predict(X_selected_input)[0]
                proba = model.predict_proba(X_selected_input)[0]
                X_selected_df = pd.DataFrame(X_selected_input, columns=q_feats)
            else:
                # Apply selector for classical models
                X_selected = artifacts['selector'].transform(features_df)
                # Convert to DataFrame to keep feature names (silences StandardScaler warning)
                X_selected_df = pd.DataFrame(X_selected, columns=artifacts['feature_names'])

                # Scale if logistic
                if model_choice == "Logistic Regression":
                    X_selected_input = artifacts['scaler'].transform(X_selected_df)
                    # Convert scaled back to DF for consistency
                    X_selected_input = pd.DataFrame(X_selected_input, columns=artifacts['feature_names'])
                else:
                    X_selected_input = X_selected_df

                pred = model.predict(X_selected_input)[0]
                proba = model.predict_proba(X_selected_input)[0] if hasattr(model, 'predict_proba') else [1-pred, pred]

            # ── Save results to session_state so they persist across reruns ──
            st.session_state['single_pred'] = pred
            st.session_state['single_proba'] = proba
            st.session_state['single_features_df'] = features_df
            st.session_state['single_X_selected_df'] = X_selected_df
            st.session_state['single_processName'] = processName
            st.session_state['single_args'] = args
            st.session_state['single_model_choice'] = model_choice

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # ── Render results and XAI after prediction ──
    if 'single_pred' in st.session_state:
        pred         = st.session_state['single_pred']
        proba        = st.session_state['single_proba']
        features_df  = st.session_state['single_features_df']
        X_selected_df = st.session_state['single_X_selected_df']
        _processName = st.session_state['single_processName']
        _args        = st.session_state['single_args']
        _model_choice = st.session_state['single_model_choice']

        st.subheader("Prediction Result")
        if pred == 1:
            st.error(f"🚨 **Attack** (cryptominer) with probability {proba[1]:.3f}")
        else:
            st.success(f"✅ **Normal** with probability {proba[0]:.3f}")

        with st.expander("Show feature values (after preprocessing)"):
            st.dataframe(features_df)

        # --- AI EXPLANATION (LOCAL) - runs automatically ---
        st.divider()
        st.subheader("🤖 AI Explanation (Why this prediction?)")
        with st.spinner("Computing SHAP explanation..."):
                try:
                    import shap as shap_lib
                    import matplotlib
                    matplotlib.use("Agg")

                    # ── Step 1: get the right model and input ──────────────
                    explain_model = get_model(_model_choice)
                    # Always use the unscaled selected features for TreeExplainer
                    X_explain = X_selected_df  # pd.DataFrame with feature names

                    # ── Step 2: build the correct explainer per model ──────
                    instance_shap = None
                    expected_val  = None

                    if _model_choice == "Logistic Regression":
                        # LinearExplainer needs a background dataset; use zeros as proxy
                        bg = np.zeros((1, X_explain.shape[1]))
                        explainer_lr = shap_lib.LinearExplainer(
                            explain_model,
                            bg,
                            feature_perturbation="interventional"
                        )
                        sv = explainer_lr.shap_values(X_explain)
                        # LinearExplainer returns (n_samples, n_features) directly
                        sv = np.array(sv)
                        if sv.ndim == 3:          # multiclass fallback
                            sv = sv[1]
                        instance_shap = sv[0]
                        expected_val  = float(explainer_lr.expected_value
                                              if np.isscalar(explainer_lr.expected_value)
                                              else explainer_lr.expected_value[1])

                    elif _model_choice in ("Random Forest", "XGBoost", "LightGBM", "Ensemble (soft voting)"):
                        # For ensemble use the saved XGB explainer (best proxy);
                        # for individual tree models load their own explainer.
                        model_explainer_map = {
                            "Random Forest":        "shap_explainer_rf.pkl",
                            "XGBoost":              "shap_explainer.pkl",
                            "LightGBM":             "shap_explainer_lgb.pkl",
                            "Ensemble (soft voting)":"shap_explainer.pkl",
                        }
                        ep = os.path.join(MODEL_DIR, model_explainer_map[_model_choice])
                        if os.path.exists(ep):
                            tree_exp = joblib.load(ep)
                        else:
                            # Build on-the-fly for the actual model
                            actual = explain_model
                            if _model_choice == "Ensemble (soft voting)":
                                # use the xgb sub-estimator
                                actual = dict(explain_model.named_estimators_).get("xgb", explain_model.estimators_[0])
                            tree_exp = shap_lib.TreeExplainer(actual)

                        sv = tree_exp.shap_values(X_explain)
                        # Normalise: RF returns list [neg, pos]; XGB/LGB returns ndarray
                        if isinstance(sv, list) and len(sv) > 1:
                            sv = np.array(sv[1])
                        else:
                            sv = np.array(sv)
                        if sv.ndim == 3:
                            sv = sv[:, :, 1]       # multiclass → positive class
                        instance_shap = sv[0]      # first (only) row

                        ev = tree_exp.expected_value
                        if isinstance(ev, (list, np.ndarray)):
                            expected_val = float(ev[1]) if len(ev) > 1 else float(ev[0])
                        else:
                            expected_val = float(ev)

                    # ── Step 3: render ─────────────────────────────────────
                    if instance_shap is not None:
                        feat_names = artifacts['feature_names']

                        # --- Waterfall chart ---
                        explanation = shap_lib.Explanation(
                            values        = instance_shap,
                            base_values   = expected_val,
                            data          = X_explain.values[0],
                            feature_names = feat_names,
                        )
                        fig_wf, _ = plt.subplots(figsize=(6, 3))
                        shap_lib.waterfall_plot(explanation, show=False)
                        plt.tight_layout()
                        st.pyplot(fig_wf, clear_figure=True, use_container_width=False)

                        # --- SHAP table ---
                        shap_df = pd.DataFrame({
                            'Feature':    feat_names,
                            'SHAP Value': instance_shap,
                            'Direction':  ['⬆ Attack' if v > 0 else '⬇ Normal' for v in instance_shap]
                        }).reindex(
                            pd.Series(instance_shap).abs().sort_values(ascending=False).index
                        ).head(10).reset_index(drop=True)

                        # --- Local rule-based plain-English explanation (no API key needed) ---

                        FEATURE_EXPLANATIONS = {
                            'time_sec':             "the timestamp of this event (high values = late in the session, common in long-running miners)",
                            'eventId':              "the syscall number (certain syscalls like connect/clone are heavily used by miners)",
                            'has_suspicious_path':  "a file path containing known miner keywords (xmrig, stratum, monero, etc.) was detected",
                            'suspicious_count':     "how many miner-related keywords appeared in the file path arguments",
                            'has_network_operation':"the process made a network-related syscall (connect, bind, sendto) — miners connect to mining pools",
                            'has_file_operation':   "the process accessed a suspicious file type (.sh, .bin, .exe, .py) — common for miner droppers",
                            'has_process_operation':"the process spawned or interacted with other processes — miners often fork worker threads",
                            'path_depth':           "how deep in the filesystem the accessed path is (very deep paths can hide miner binaries)",
                            'arg_entropy':          "randomness in the syscall arguments — high entropy can indicate obfuscated miner config or encoded payloads",
                            'process_event_count':  "how many syscall events this process generated (miners are extremely active and produce thousands of events)",
                            'proc_name_len':        "the length of the process name (unusually long/short names can indicate renamed miner binaries)",
                            'proc_name_digits':     "digits in the process name (miners sometimes use random numeric names to avoid detection)",
                            'proc_name_special':    "special characters in the process name (can indicate obfuscated process names)",
                            'num_args':             "how many arguments were passed in this syscall",
                            'argsNum':              "number of syscall arguments (miners pass many arguments to configure pool connections)",
                            'returnValue':          "whether the syscall succeeded (consistent success means the miner is operating normally)",
                            'ret_success':          "the syscall returned successfully — a working miner will have mostly successful syscalls",
                            'eventName_freq':       "how common this type of syscall is (rare syscalls from a miner process are more suspicious)",
                            'processName_freq':     "how common this process name is across the dataset (unknown/rare process names are suspicious)",
                            'num_file_args':        "number of file-related arguments in this syscall",
                            'num_network_args':     "number of network-related arguments (IP, port, address) — high values suggest pool communication",
                            'avg_path_depth':       "average depth of all file paths accessed — miners accessing deep system directories is suspicious",
                            'unique_extensions':    "variety of file extensions accessed — miners touching many file types may be scanning the system",
                        }

                        def classify_attack(_proc, _args_raw, _shap_df):
                            """Determine the most likely attack type from process name and args."""
                            p = _proc.lower()
                            a = str(_args_raw).lower()
                            if any(kw in p or kw in a for kw in ['xmrig', 'xmr']):
                                return "XMRig Monero (XMR) Cryptominer", "Critical"
                            if 'stratum' in a or 'pool' in a:
                                return "Stratum Mining Pool Connection", "Critical"
                            if any(kw in p or kw in a for kw in ['ethminer', 'eth', 'ethereum']):
                                return "Ethereum Cryptominer", "Critical"
                            if any(kw in p or kw in a for kw in ['monero', 'cryptonight']):
                                return "Monero CryptoNight Miner", "Critical"
                            if any(kw in p for kw in ['miner', 'mine']):
                                return "Generic Cryptominer Process", "High"
                            # Check SHAP features for clues
                            top_feats = _shap_df[_shap_df['SHAP Value'] > 0]['Feature'].tolist()
                            if 'has_network_operation' in top_feats and 'process_event_count' in top_feats:
                                return "Suspected Cryptominer — High Network + CPU Activity", "High"
                            if 'has_suspicious_path' in top_feats:
                                return "Suspected Miner Dropper / Installer Script", "High"
                            if 'process_event_count' in top_feats:
                                return "Suspected Resource-Hijacking Process", "Medium"
                            return "Anomalous Process — Possible Cryptominer", "Medium"

                        def explain_feature(fname, fval, shap_val):
                            """Return a plain-English sentence for one feature."""
                            desc = FEATURE_EXPLANATIONS.get(fname, f"the value of '{fname}'")
                            direction = "pushed the model toward **Attack**" if shap_val > 0 else "pushed the model toward **Normal**"
                            strength = "strongly" if abs(shap_val) > 5 else ("moderately" if abs(shap_val) > 1 else "slightly")
                            return f"- **{fname}** = `{fval:.4g}` — {desc}. This feature {strength} {direction}."

                        def generate_local_report(_pred, _proba, _processName, _args_raw, _shap_df, _X_explain):
                            attack_type, threat_level = classify_attack(_processName, _args_raw, _shap_df)
                            confidence = _proba[1] if _pred == 1 else _proba[0]
                            lines = []

                            # ── Section 1: Classification ──────────────────────────
                            lines.append("### 🔍 Attack Classification")
                            if _pred == 1:
                                lines.append(f"**{attack_type}**")
                                lines.append(f"The model classified this event as a **cryptomining attack** with **{confidence:.1%} confidence**. "
                                             f"The process `{_processName}` exhibits behaviour consistent with {attack_type.lower()}.")
                            else:
                                lines.append("**Benign / Normal Activity**")
                                lines.append(f"The model classified this event as **normal** with **{confidence:.1%} confidence**. "
                                             f"The process `{_processName}` does not show significant indicators of cryptomining activity.")

                            # ── Section 2: Why flagged ─────────────────────────────
                            lines.append("\n### 🧠 Why the Model Made This Decision")
                            attack_feats = _shap_df[_shap_df['SHAP Value'] > 0]
                            normal_feats = _shap_df[_shap_df['SHAP Value'] < 0]
                            feat_vals = _X_explain.iloc[0]

                            if _pred == 1 and not attack_feats.empty:
                                lines.append("The following features most strongly indicated an **attack**:")
                                for _, r in attack_feats.head(5).iterrows():
                                    fval = feat_vals.get(r['Feature'], 0) if r['Feature'] in feat_vals.index else 0
                                    lines.append(explain_feature(r['Feature'], fval, r['SHAP Value']))
                            elif _pred == 0 and not normal_feats.empty:
                                lines.append("The following features most strongly indicated **normal** behaviour:")
                                for _, r in normal_feats.head(5).iterrows():
                                    fval = feat_vals.get(r['Feature'], 0) if r['Feature'] in feat_vals.index else 0
                                    lines.append(explain_feature(r['Feature'], fval, r['SHAP Value']))

                            # ── Section 3: Attack mechanics ────────────────────────
                            lines.append("\n### ⚙️ What Is Happening")
                            mechanics = []
                            a_lower = str(_args_raw).lower()
                            p_lower = _processName.lower()

                            if 'stratum' in a_lower or 'pool' in a_lower:
                                mechanics.append("🌐 The process is **connecting to a mining pool** over the network using the Stratum protocol, which is the standard communication method for cryptominers to receive work and submit results.")
                            if any(kw in p_lower or kw in a_lower for kw in ['xmrig', 'monero', 'cryptonight']):
                                mechanics.append("⛏️ **XMRig or a Monero-compatible miner** is running. It uses the CPU/GPU to solve CryptoNight hash puzzles and earn cryptocurrency for the attacker.")
                            top_feats = _shap_df['Feature'].tolist()
                            if 'process_event_count' in top_feats and _pred == 1:
                                mechanics.append("📈 The process has generated an **unusually high number of syscall events**, indicating continuous, intensive computation typical of a miner running in the background.")
                            if 'has_network_operation' in top_feats and _pred == 1:
                                mechanics.append("📡 **Network syscalls** (connect/sendto/recvfrom) were detected, suggesting the miner is communicating with an external pool server to submit hashes and receive new work.")
                            if 'has_suspicious_path' in top_feats and _pred == 1:
                                mechanics.append("📁 A **suspicious file path** was accessed — likely the miner binary or configuration file hidden under a non-obvious path to avoid detection.")
                            if 'has_file_operation' in top_feats and _pred == 1:
                                mechanics.append("🗂️ The process accessed **executable or script files** (.sh, .bin, .py, .exe), which may indicate the miner is setting up persistence or dropping additional payloads.")
                            if 'arg_entropy' in top_feats and _pred == 1:
                                mechanics.append("🔐 **High argument entropy** was detected — the miner's configuration or pool address appears to be obfuscated or encoded to evade simple keyword detection.")
                            if not mechanics:
                                if _pred == 1:
                                    mechanics.append("The process exhibits a combination of anomalous syscall patterns that collectively match known cryptominer behaviour, even without a single dominant indicator.")
                                else:
                                    mechanics.append("The process syscall pattern is consistent with normal system activity. No cryptomining indicators were detected in the arguments, network calls, or file accesses.")
                            lines.extend(mechanics)

                            # ── Section 4: Threat level + actions ─────────────────
                            lines.append("\n### 🚨 Threat Level & Recommended Actions")
                            threat_colors = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢", "Informational": "🔵"}
                            if _pred == 0:
                                threat_level = "Low"
                            emoji = threat_colors.get(threat_level, "⚪")
                            lines.append(f"**Threat Level: {emoji} {threat_level}**")

                            if _pred == 1:
                                actions = [
                                    f"1. **Immediately isolate** the host running `{_processName}` from the network to stop pool communication.",
                                    f"2. **Kill the process** `{_processName}` (use `kill -9 <PID>`) and check for cron jobs or systemd services that restart it.",
                                    "3. **Search for persistence** — check `/etc/cron*`, `~/.bashrc`, `~/.profile`, `/etc/rc.local`, and systemd unit files for miner entries.",
                                    "4. **Scan for miner binaries** using `find / -name 'xmrig' -o -name '*.bin' 2>/dev/null` and remove any found.",
                                    "5. **Review system resource usage** (CPU/memory) before and after to confirm the miner is fully removed.",
                                    "6. **Audit user accounts** for unauthorised additions and rotate all credentials on the affected host.",
                                ]
                            else:
                                actions = [
                                    "1. **No immediate action required** — this event appears benign.",
                                    "2. **Continue monitoring** this process if it appears in future alerts, as behaviour can change.",
                                    "3. **Verify** the process is expected on this host as part of normal operations.",
                                ]
                            lines.extend(actions)
                            return "\n\n".join(lines)

                        # ── Render the report ──────────────────────────────────────
                        st.markdown("### 🤖 AI Security Analysis")
                        report_md = generate_local_report(
                            pred, proba, _processName, _args,
                            shap_df, X_explain
                        )
                        if pred == 1:
                            st.error(report_md)
                        else:
                            st.success(report_md)

                        # ── PDF download of the security report ────────────────────
                        def build_report_pdf(_report_md, _pred, _proba, _processName, _model_choice, _shap_df):
                            import re as _re

                            # Map common Unicode to ASCII, then strip anything remaining
                            _UNICODE_MAP = {
                                '\u2014': '-', '\u2013': '-', '\u2012': '-',
                                '\u2019': "'", '\u2018': "'",
                                '\u201c': '"', '\u201d': '"',
                                '\u2022': '*', '\u2192': '->',
                                '\u26a0': '(!)', '\u2714': 'OK', '\u2718': 'X',
                                '\u00a0': ' ',
                            }
                            def _clean(text):
                                for uc, asc in _UNICODE_MAP.items():
                                    text = text.replace(uc, asc)
                                text = _re.sub(r'\*\*|`', '', text)        # strip markdown
                                text = _re.sub(r'[^\x00-\x7F]', '', text)  # strip all remaining non-ASCII (emojis etc)
                                return text.strip()

                            pdf = FPDF()
                            pdf.add_page()

                            # ── Header banner ──────────────────────────────────────
                            banner_color = (192, 57, 43) if _pred == 1 else (39, 174, 96)
                            pdf.set_fill_color(*banner_color)
                            pdf.rect(0, 0, 210, 38, 'F')
                            pdf.set_font("Helvetica", "B", 18)
                            pdf.set_text_color(255, 255, 255)
                            pdf.set_xy(0, 6)
                            pdf.cell(210, 10, "Cryptomining Detection - Security Report", align='C', new_x="LMARGIN", new_y="NEXT")
                            verdict_txt = "ATTACK DETECTED" if _pred == 1 else "NORMAL - No Threat"
                            pdf.set_font("Helvetica", "B", 13)
                            pdf.cell(210, 8, verdict_txt, align='C', new_x="LMARGIN", new_y="NEXT")
                            conf = _proba[1] if _pred == 1 else _proba[0]
                            pdf.set_font("Helvetica", "", 10)
                            pdf.cell(210, 8, _clean(f"Confidence: {conf:.1%}   |   Process: {_processName}   |   Model: {_model_choice}"), align='C', new_x="LMARGIN", new_y="NEXT")

                            pdf.set_text_color(0, 0, 0)
                            pdf.ln(6)

                            # ── Helper: write a section ────────────────────────────
                            def write_section(title, body_lines):
                                pdf.set_fill_color(52, 73, 94)
                                pdf.set_text_color(255, 255, 255)
                                pdf.set_font("Helvetica", "B", 11)
                                pdf.cell(0, 8, f"  {_clean(title)}", fill=True, new_x="LMARGIN", new_y="NEXT")
                                pdf.set_text_color(30, 30, 30)
                                pdf.set_font("Helvetica", "", 9)
                                pdf.ln(2)
                                for line in body_lines:
                                    clean = _clean(line)
                                    if not clean or clean.startswith("#"):
                                        continue
                                    pdf.set_x(12)
                                    pdf.multi_cell(185, 5, clean)
                                    pdf.ln(1)
                                pdf.ln(3)

                            # ── Parse markdown into sections ───────────────────────
                            sections = {}
                            current_sec = "intro"
                            sections[current_sec] = []
                            for line in _report_md.split("\n"):
                                if line.startswith("###"):
                                    current_sec = _re.sub(r'[^\x00-\x7F#\s\w]', '', line).replace("###", "").strip()
                                    sections[current_sec] = []
                                else:
                                    sections[current_sec].append(line)

                            section_labels = {
                                "intro": "Summary",
                                "Attack Classification": "1. Attack Classification",
                                "Why the Model Made This Decision": "2. Why the Model Flagged This",
                                "What Is Happening": "3. What Is Happening (Attack Mechanics)",
                                "Threat Level & Recommended Actions": "4. Threat Level & Recommended Actions",
                            }
                            for sec_key, sec_lines in sections.items():
                                label = section_labels.get(sec_key.strip(), sec_key.strip() or "Details")
                                write_section(label, sec_lines)

                            # ── SHAP feature table ─────────────────────────────────
                            pdf.set_fill_color(52, 73, 94)
                            pdf.set_text_color(255, 255, 255)
                            pdf.set_font("Helvetica", "B", 11)
                            pdf.cell(0, 8, "  5. Top SHAP Feature Contributions", fill=True, new_x="LMARGIN", new_y="NEXT")
                            pdf.set_text_color(0, 0, 0)
                            pdf.ln(2)

                            pdf.set_fill_color(220, 220, 220)
                            pdf.set_font("Helvetica", "B", 9)
                            pdf.set_x(12)
                            pdf.cell(70, 7, "Feature", border=1, fill=True, align='C')
                            pdf.cell(35, 7, "SHAP Value", border=1, fill=True, align='C')
                            pdf.cell(40, 7, "Direction", border=1, fill=True, align='C')
                            pdf.ln()

                            pdf.set_font("Helvetica", "", 9)
                            for i, row in _shap_df.iterrows():
                                fill = (249, 249, 249) if i % 2 == 0 else (255, 255, 255)
                                pdf.set_fill_color(*fill)
                                txt_color = (192, 57, 43) if row['SHAP Value'] > 0 else (39, 174, 96)
                                pdf.set_text_color(*txt_color)
                                pdf.set_x(12)
                                pdf.cell(70, 6, _clean(str(row['Feature']))[:35], border=1, fill=True)
                                pdf.cell(35, 6, f"{row['SHAP Value']:+.4f}", border=1, fill=True, align='C')
                                pdf.cell(40, 6, _clean(str(row['Direction'])), border=1, fill=True, align='C')
                                pdf.ln()
                            pdf.set_text_color(0, 0, 0)
                            pdf.ln(4)

                            # ── Footer ─────────────────────────────────────────────
                            pdf.set_y(-20)
                            pdf.set_font("Helvetica", "I", 8)
                            pdf.set_text_color(127, 127, 127)
                            pdf.cell(0, 8, f"Generated by Cryptomining Detector AI  |  {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}  |  Model: {_model_choice}", align='C')

                            return bytes(pdf.output())

                        pdf_bytes = build_report_pdf(report_md, pred, proba, _processName, _model_choice, shap_df)
                        st.download_button(
                            label="📄 Download Security Report as PDF",
                            data=pdf_bytes,
                            file_name=f"security_report_{_processName}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            key="xai_pdf_download"
                        )

                        with st.expander("Full SHAP values (top 10 features)"):
                            st.dataframe(shap_df)

                        # --- Bar chart fallback ---
                        fig_bar, ax = plt.subplots(figsize=(9, 4))
                        colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in shap_df['SHAP Value']]
                        ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors, edgecolor='white')
                        ax.axvline(0, color='white', linewidth=0.8, linestyle='--')
                        ax.set_xlabel("SHAP Value (positive = towards Attack)")
                        ax.set_title("Feature Impact on This Prediction")
                        ax.invert_yaxis()
                        plt.tight_layout()
                        st.pyplot(fig_bar, clear_figure=True)

                    else:
                        st.warning("Could not compute SHAP values for this model.")

                    # Heuristic reminder
                    if any(kw in (_processName.lower() + _args.lower()) for kw in MINER_KEYWORDS) and pred == 0:
                        st.warning("⚠️ **Heuristic Alert**: Miner keywords detected but model says 'Normal'. Try the **XMRig Preset** for a definitive test.")

                except Exception as xai_err:
                    st.error(f"XAI Error: {xai_err}")
                    st.info("Tip: Make sure you have run `python model.py` to generate SHAP explainer files in the `models/` folder.")

# ---------- Batch Prediction ----------
with tab2:
    st.header("Batch prediction from CSV")
    uploaded_file = st.file_uploader("Upload a CSV file with the same raw columns as training", type=['csv'])
    if 'batch_result_df' not in st.session_state:
        st.session_state['batch_result_df'] = None
    if 'batch_invalid_args_count' not in st.session_state:
        st.session_state['batch_invalid_args_count'] = 0
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.write("Preview:", df_batch.head())

        if st.button("Run Batch Prediction", key="batch"):
            if model is None:
                st.error(f"Model '{model_choice}' could not be loaded. Train artifacts with `python model.py`.")
                st.stop()
            # Clean column names (strip whitespace)
            df_batch.columns = [c.strip() for c in df_batch.columns]
            
            # First compute process_event_count for all rows if columns exist
            required_cols = ['processId', 'eventId', 'args', 'timestamp', 'processName', 'returnValue']
            missing_cols = [c for c in required_cols if c not in df_batch.columns]
            
            if missing_cols:
                st.error(f"Missing required columns in CSV: {', '.join(missing_cols)}")
                st.write("Columns found in your file:", list(df_batch.columns))
                st.stop()

            try:
                process_event_counts = df_batch.groupby('processId')['eventId'].transform('count')
            except KeyError as e:
                st.error(f"Groupby failed: {e}. Please ensure 'processId' and 'eventId' are present.")
                st.write("Columns found:", list(df_batch.columns))
                st.stop()

            invalid_args_count = 0
            for args_val in df_batch['args']:
                try:
                    _ = parse_args_list(args_val)
                except (ValueError, SyntaxError, TypeError, AttributeError, json.JSONDecodeError):
                    invalid_args_count += 1
            
            results = []
            batch_feature_frames = []
            batch_indexes = []
            for idx, row in df_batch.iterrows():
                try:
                    features_df = preprocess_row(
                        row,
                        artifacts['freq_maps'],
                        process_event_counts=process_event_counts,
                        show_parse_warning=False,
                    )
                    
                    batch_feature_frames.append(features_df)
                    batch_indexes.append(idx)
                except Exception as e:
                    results.append({'index': idx, 'error': str(e)})

            # Run model inference in one batch for speed.
            if batch_feature_frames:
                all_features = pd.concat(batch_feature_frames, ignore_index=True)
                if model_choice == "Quantum SVM":
                    q_feats = artifacts['q_features']
                    X_selected_input = all_features.reindex(columns=q_feats, fill_value=0).values
                else:
                    X_selected = artifacts['selector'].transform(all_features)
                    X_selected_df = pd.DataFrame(X_selected, columns=artifacts['feature_names'])
                    if model_choice == "Logistic Regression":
                        scaled = artifacts['scaler'].transform(X_selected_df)
                        X_selected_input = pd.DataFrame(scaled, columns=artifacts['feature_names'])
                    else:
                        X_selected_input = X_selected_df

                preds = model.predict(X_selected_input)
                if hasattr(model, 'predict_proba'):
                    probas = model.predict_proba(X_selected_input)
                else:
                    probas = np.column_stack([1 - preds, preds])

                for i, idx in enumerate(batch_indexes):
                    pred = int(preds[i])
                    proba = probas[i]
                    results.append({
                        'index': idx,
                        'prediction': 'Attack' if pred == 1 else 'Normal',
                        'probability_attack': float(proba[1]),
                        'probability_normal': float(proba[0])
                    })

            result_df = pd.DataFrame(results)
            if 'index' in result_df.columns:
                result_df = result_df.sort_values('index')
            result_df = result_df.reset_index(drop=True)
            st.session_state['batch_result_df'] = result_df
            st.session_state['batch_invalid_args_count'] = invalid_args_count

        result_df = st.session_state.get('batch_result_df')
        invalid_args_count = st.session_state.get('batch_invalid_args_count', 0)
        if result_df is not None and not result_df.empty:
            st.subheader("Predictions")
            st.dataframe(result_df)

            # ---------- Batch visualizations ----------
            pred_only_df = result_df[result_df['error'].isna()] if 'error' in result_df.columns else result_df
            if not pred_only_df.empty and 'prediction' in pred_only_df.columns:
                st.markdown("### 📈 Batch Visualizations")
                vcol1, vcol2 = st.columns(2)

                with vcol1:
                    class_counts = pred_only_df['prediction'].value_counts()
                    fig_cls, ax_cls = plt.subplots(figsize=(6, 4))
                    colors = ['#e74c3c' if lbl == 'Attack' else '#2ecc71' for lbl in class_counts.index]
                    ax_cls.bar(class_counts.index, class_counts.values, color=colors)
                    ax_cls.set_title("Prediction Class Distribution")
                    ax_cls.set_xlabel("Class")
                    ax_cls.set_ylabel("Count")
                    for i, val in enumerate(class_counts.values):
                        ax_cls.text(i, val, str(val), ha='center', va='bottom')
                    st.pyplot(fig_cls)

                with vcol2:
                    if 'probability_attack' in pred_only_df.columns:
                        fig_prob, ax_prob = plt.subplots(figsize=(6, 4))
                        ax_prob.hist(pred_only_df['probability_attack'], bins=20, color='#3498db', edgecolor='white')
                        ax_prob.set_title("Attack Probability Distribution")
                        ax_prob.set_xlabel("Probability of Attack")
                        ax_prob.set_ylabel("Rows")
                        st.pyplot(fig_prob)

                if 'probability_attack' in pred_only_df.columns:
                    low, med, high = st.columns(3)
                    low.metric("Avg Attack Probability", f"{pred_only_df['probability_attack'].mean():.3f}")
                    med.metric("Max Attack Probability", f"{pred_only_df['probability_attack'].max():.3f}")
                    high.metric("Min Attack Probability", f"{pred_only_df['probability_attack'].min():.3f}")

            if invalid_args_count > 0:
                st.info(
                    f"Args parsing notice: {invalid_args_count} row(s) had invalid "
                    "args format and were processed with default args features."
                )
            if 'error' in result_df.columns:
                error_rows = result_df['error'].notna().sum()
                if error_rows > 0:
                    st.error(f"Batch processing errors: {error_rows} row(s) failed.")
                    top_errors = (
                        result_df[result_df['error'].notna()]['error']
                        .value_counts()
                        .head(5)
                        .reset_index()
                    )
                    top_errors.columns = ['error_message', 'count']
                    st.write("Top error reasons:")
                    st.dataframe(top_errors)

            col_dl1, col_dl2 = st.columns(2)
            csv = result_df.to_csv(index=False).encode('utf-8')
            with col_dl1:
                st.download_button("📥 Download results as CSV", csv, "predictions.csv", "text/csv")
            
            with col_dl2:
                render_pdf_download(
                    result_df,
                    "Cryptomining Detection Report",
                    "Analysis Prediction Results",
                    "predictions.pdf",
                    "batch_predictions"
                )
        elif result_df is not None and result_df.empty:
            st.warning("No predictions were produced. Please verify the CSV content and required columns.")

# ---------- Insights ----------
with tab3:
    st.header("Model Insights")

    # ---------- Model Insights Plot ----------
    st.subheader("📊 Global Feature Importance")
    try:
        if model_choice == "Logistic Regression":
            importances = np.abs(model.coef_[0])
        elif model_choice == "Ensemble (soft voting)":
            # For ensemble, use global SHAP importance as a proxy
            shap_vals = load_global_shap_values()
            if isinstance(shap_vals, list) and len(shap_vals) > 1:
                shap_vals = np.array(shap_vals[1])
            else:
                shap_vals = np.array(shap_vals)
            importances = np.abs(shap_vals).mean(0)
        else:
            importances = model.feature_importances_

        selected_feature_names = artifacts['feature_names']
        imp_df = pd.DataFrame({'feature': selected_feature_names, 'importance': importances})
        imp_df = imp_df.sort_values('importance', ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(imp_df['feature'], imp_df['importance'], color='skyblue')
        ax.set_xlabel('Relative Impact Score')
        ax.set_title(f'Top Structural Indicators for {model_choice}')
        ax.invert_yaxis()
        st.pyplot(fig)
        st.dataframe(imp_df)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 CSV: Feature Importance", imp_df.to_csv(index=False), "feature_importance.csv", "text/csv")
        with c2:
            render_pdf_download(
                imp_df,
                "Feature Importance Report",
                f"Model: {model_choice}",
                "feature_importance.pdf",
                "feature_importance"
            )
    except Exception:
        st.write(f"Global importance for {model_choice} is calculated via the SHAP dashboard below.")

    # ---------- Explainable AI (SHAP) ----------
    st.divider()
    st.subheader("💡 Behavioral Impact Map (SHAP Analysis)")
    shap_vals = load_global_shap_values()
    if shap_vals is not None:
        st.write("This map shows the strongest behavioral signals across the whole dataset.")
        if isinstance(shap_vals, list) and len(shap_vals) > 1:
            shap_vals = np.array(shap_vals[1])
        else:
            shap_vals = np.array(shap_vals)
        global_shap = np.abs(shap_vals).mean(0)
        shap_imp_df = pd.DataFrame({
            'feature': artifacts['feature_names'],
            'impact': global_shap
        }).sort_values('impact', ascending=False).head(15)

        fig_sh, ax_sh = plt.subplots(figsize=(10, 7))
        ax_sh.barh(shap_imp_df['feature'], shap_imp_df['impact'], color='orange')
        ax_sh.set_xlabel('Average Impact Magnitude')
        ax_sh.set_title('Top Behavioral "Smoking Guns"')
        ax_sh.invert_yaxis()
        st.pyplot(fig_sh)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 CSV: SHAP Behavioral Map", shap_imp_df.to_csv(index=False), "shap_impact.csv", "text/csv")
        with c2:
            render_pdf_download(
                shap_imp_df,
                "Behavioral Impact Report",
                "Global SHAP Values",
                "shap_impact.pdf",
                "shap_impact"
            )
    else:
        st.info("Global SHAP artifacts not found. Run `python model.py` to generate them.")
    if False and model_choice == "Quantum SVM" and QUANTUM_AVAILABLE:
        st.divider()
        st.subheader("Quantum Circuit Architecture")
        st.write("This diagram represents the Quantum Feature Map (ZZFeatureMap) used to encode classical data into quantum states.")
        
        qe = QuantumEnhancer(num_qubits=4)
        circ = qe.feature_map.compose(qe.ansatz)
        try:
            fig_circ = circ.draw(output='mpl', style='iqp')
            st.pyplot(fig_circ)
        except Exception as e:
            st.warning(
                "Could not render matplotlib quantum circuit diagram. "
                "Showing text diagram fallback instead."
            )
            st.code(str(circ.draw(output='text')))
            log_warning("Quantum circuit render warning", e)
        
        st.write("**Quantum Feature Mapping:** Classical features are mapped to a high-dimensional Hilbert space using the ZZFeatureMap kernel.")
    elif False and model_choice == "Quantum SVM":
        st.warning("Quantum visualizations are unavailable because Qiskit dependencies are not installed or incompatible.")
    elif model_choice == "Logistic Regression":
        st.subheader("Logistic Regression Coefficients")
        coef = model.coef_[0]
        selected_feature_names = artifacts['feature_names']
        coef_df = pd.DataFrame({'feature': selected_feature_names, 'coefficient': coef})
        coef_df = coef_df.sort_values('coefficient', ascending=False)
        st.dataframe(coef_df)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 CSV: Coefficients", coef_df.to_csv(index=False), "logistic_coefficients.csv", "text/csv")
        with c2:
            render_pdf_download(
                coef_df,
                "Logistic Regression Coefficients",
                "Feature Weights Analysis",
                "logistic_coefficients.pdf",
                "logistic_coefficients"
            )
    else:
        st.info("Ensemble model does not provide direct feature importance.")

    st.markdown("---")
    st.subheader("Model Performance (from validation)")
    # Load final_results.csv if available
    try:
        perf_df = pd.read_csv(f"{MODEL_DIR}/final_results.csv", index_col=0)
        st.dataframe(perf_df)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 CSV: Performance", perf_df.to_csv(), "performance_metrics.csv", "text/csv")
        with c2:
            # Need to ensure index is included for performance table
            pdf_perf = perf_df.copy().reset_index()
            render_pdf_download(
                pdf_perf,
                "Model Performance Report",
                "Validation Metrics",
                "performance.pdf",
                "performance_metrics"
            )
    except FileNotFoundError:
        st.write("Performance metrics file not found.")