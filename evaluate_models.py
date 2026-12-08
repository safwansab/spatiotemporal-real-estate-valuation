import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


def main():
    df = pd.read_csv("california_housing.csv").dropna()

    # Detect target column automatically
    target_col = "MedHouseVal" if "MedHouseVal" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_paths = {
        "Random Forest": "house_price_model.pkl",
        "XGBoost": os.path.join("models", "xgb_model.pkl"),
        "CatBoost": os.path.join("models", "catboost_model.pkl"),
    }

    results = []
    for name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"[SKIP] {name} not found at {path}")
            continue

        model = joblib.load(path)
        # Align columns if model stores feature names
        if hasattr(model, "feature_names_in_"):
            X_eval = X_test[list(model.feature_names_in_)]
        else:
            X_eval = X_test

        t0 = time.perf_counter()
        preds = model.predict(X_eval)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)

        results.append(
            {
                "Model": name,
                "R2_Score": round(r2, 4),
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "Batch_Inference_ms": round(latency_ms, 2),
            }
        )

    res_df = pd.DataFrame(results)
    print("\n=== FINAL MODEL BENCHMARK COMPARISON ===")
    print(res_df.to_string(index=False))
    res_df.to_csv("model_benchmark_results.csv", index=False)

    # Save comparison bar chart for your report/PPT
    if not res_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(res_df["Model"], res_df["R2_Score"], color=["#2E86AB", "#F18F01", "#C73E1D"])
        axes[0].set_title("R² Score (Higher is Better)")
        axes[0].set_ylim(0, 1.0)

        axes[1].bar(res_df["Model"], res_df["MAE"], color=["#2E86AB", "#F18F01", "#C73E1D"])
        axes[1].set_title("Mean Absolute Error (Lower is Better)")

        plt.tight_layout()
        plt.savefig("model_comparison.png", dpi=200)
        print("\nSaved model_comparison.png and model_benchmark_results.csv")


if __name__ == "__main__":
    main()