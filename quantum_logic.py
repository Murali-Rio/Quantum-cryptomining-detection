
import numpy as np
import os
import joblib

try:
    from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    QISKIT_AVAILABLE = True
except Exception:
    RealAmplitudes            = None
    ZZFeatureMap              = None
    FidelityQuantumKernel     = None
    QISKIT_AVAILABLE          = False

from sklearn.svm import SVC
import shap


class QuantumEnhancer:
    """Wraps a Qiskit quantum kernel for use with a classical SVM."""

    def __init__(self, num_qubits: int = 4):
        if not QISKIT_AVAILABLE:
            raise ImportError(
                "Quantum dependencies unavailable. "
                "Install qiskit and qiskit-machine-learning."
            )
        self.num_qubits  = num_qubits
        self.feature_map = ZZFeatureMap(
            feature_dimension=num_qubits, reps=1, entanglement='linear'
        )
        # ansatz kept for potential VQC extension; not used in QSVM path
        self.ansatz  = RealAmplitudes(num_qubits=num_qubits, reps=1)
        self.kernel  = FidelityQuantumKernel(feature_map=self.feature_map)

    def get_quantum_kernel_matrix(
        self,
        X1: np.ndarray,
        X2: np.ndarray = None,
    ) -> np.ndarray:
        """
        Returns the quantum kernel (Gram) matrix.
        FIX 3: values are clipped to [0, 1] to avoid numerical issues.
        """
        K = self.kernel.evaluate(x_vec=X1, y_vec=X2)
        return np.clip(K, 0.0, 1.0)

    def train_qsvm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> SVC:
        """
        Trains and returns a Quantum SVM (SVC with quantum kernel).
        The returned model exposes predict / predict_proba.
        """
        qsvm = SVC(kernel=self.get_quantum_kernel_matrix, probability=True)
        qsvm.fit(X_train, y_train)
        return qsvm

    # FIX 4: persistence helpers
    @staticmethod
    def save_model(model, path: str) -> None:
        joblib.dump(model, path)

    @staticmethod
    def load_model(path: str):
        return joblib.load(path)


def explain_with_shap(model, X_train: np.ndarray, X_test: np.ndarray,
                      feature_names: list):
    """
    Compute SHAP values for any model that exposes predict_proba.

    FIX 1:
      The background predict function is wrapped so it returns a 1-D array
      (positive-class probability only).  This ensures KernelExplainer
      returns shap_values as a single 2-D ndarray [n_samples, n_features]
      instead of a list, which is consistent with what TreeExplainer returns
      for binary classification and simplifies downstream usage in app.py.

    Returns
    -------
    explainer  : shap.KernelExplainer
    shap_values: np.ndarray, shape (n_test_samples, n_features)
                 Positive-class SHAP values.
    """
    if not hasattr(model, 'predict_proba'):
        return None, None

    # Use a small background set for speed
    background = X_train[:50] if len(X_train) > 50 else X_train
    test_set   = X_test[:20]  if len(X_test)  > 20 else X_test

    # FIX 1: return only positive-class column → single 2-D shap_values array
    def predict_positive_proba(X):
        return model.predict_proba(X)[:, 1]

    explainer   = shap.KernelExplainer(predict_positive_proba, background)
    shap_values = explainer.shap_values(test_set)          # ndarray (n, features)
    shap_values = np.array(shap_values)                    # ensure ndarray

    return explainer, shap_values


def plot_shap_summary(
    shap_values,
    X_test: np.ndarray,
    feature_names: list,
    save_path: str,
) -> None:
    """
    Saves a SHAP summary (beeswarm) plot to save_path.

    FIX 2: handles both list and ndarray shap_values so it works regardless
    of which explainer produced them.
    """
    import matplotlib.pyplot as plt

    # Normalise: if list (old TreeExplainer output), take positive class
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        sv, X_test,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shap_waterfall(
    explainer,
    shap_values: np.ndarray,
    X_sample: np.ndarray,
    feature_names: list,
    idx: int = 0,
    save_path: str = None,
) -> None:
    """
    Saves a SHAP waterfall plot for a single prediction instance.
    Useful for the per-prediction explanation view in the Streamlit dashboard.
    """
    import matplotlib.pyplot as plt

    sv = shap_values[idx] if shap_values.ndim == 2 else shap_values

    explanation = shap.Explanation(
        values         = sv,
        base_values    = explainer.expected_value,
        data           = X_sample[idx] if X_sample.ndim == 2 else X_sample,
        feature_names  = feature_names,
    )
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(explanation, show=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
