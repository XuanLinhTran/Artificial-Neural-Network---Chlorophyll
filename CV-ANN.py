"""
ANN model for chlorophyll prediction
Description:
- Loads dataset (no header CSV)
- Performs repeated train/test splits
- Trains ANN (MLPRegressor with scaling)
- Reports performance metrics

Requirements:
numpy, scikit-learn
"""

import time
import numpy as np
from numpy import genfromtxt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import mean_absolute_error, r2_score


# ===============================
# Utility functions
# ===============================
def compute_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def compute_mape(y_true, y_pred):
    y_true = np.where(y_true == 0, 1e-8, y_true)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


# ===============================
# Main function
# ===============================
def run_ann_with_cv(data_path, test_ratio=0.1, n_runs=20):

    start_time = time.time()

    # ---------------------------
    # Load data (no header)
    # ---------------------------
    data = genfromtxt(data_path, delimiter=",")
    X = data[:, :-1]
    y = data[:, -1]

    # ---------------------------
    # Cross-validation (hyperparameter tuning)
    # ---------------------------
    print("Running cross-validation for hyperparameter tuning...")

    best_params = CrossValidation_ANN(X, y)

    hidden_layer_sizes_ = best_params["regressor__ann__hidden_layer_sizes"]
    learning_rate_init_ = best_params["regressor__ann__learning_rate_init"]
    alpha_              = best_params["regressor__ann__alpha"]
    batch_size_         = best_params["regressor__ann__batch_size"]

    print("Best parameters:")
    print(best_params)

    # ---------------------------
    # Store results
    # ---------------------------
    results = []

    # ---------------------------
    # Repeated runs
    # ---------------------------
    for r in range(n_runs):
        print(f"Run {r+1}/{n_runs}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=r
        )

        # ---------------------------
        # Model definition
        # ---------------------------
        model = TransformedTargetRegressor(
            regressor=Pipeline([
                ("x_scaler", StandardScaler()),
                ("ann", MLPRegressor(
                    hidden_layer_sizes=hidden_layer_sizes_,
                    learning_rate_init=learning_rate_init_,
                    alpha=alpha_,
                    batch_size=batch_size_,
                    activation="relu",
                    solver="adam",
                    max_iter=1000,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=r
                ))
            ]),
            transformer=StandardScaler()
        )

        # ---------------------------
        # Train
        # ---------------------------
        model.fit(X_train, y_train)

        # ---------------------------
        # Predict
        # ---------------------------
        y_train_pred = model.predict(X_train)
        y_test_pred  = model.predict(X_test)

        # ---------------------------
        # Metrics
        # ---------------------------
        result = {
            "RMSE_train": compute_rmse(y_train, y_train_pred),
            "MAE_train": mean_absolute_error(y_train, y_train_pred),
            "MAPE_train": compute_mape(y_train, y_train_pred),
            "R2_train": r2_score(y_train, y_train_pred),

            "RMSE_test": compute_rmse(y_test, y_test_pred),
            "MAE_test": mean_absolute_error(y_test, y_test_pred),
            "MAPE_test": compute_mape(y_test, y_test_pred),
            "R2_test": r2_score(y_test, y_test_pred),
        }

        results.append(result)

    # ---------------------------
    # Average results
    # ---------------------------
    avg_results = {
        k: np.mean([r[k] for r in results])
        for k in results[0]
    }

    print("\nAverage Results over runs:")
    for k, v in avg_results.items():
        print(f"{k}: {v:.4f}")

    print(f"\nTotal time: {time.time() - start_time:.2f} seconds")

    return results, avg_results

