import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load your processed dataset (falls back to California Housing if CSV isn't saved yet)
def load_dataset():
    csv_path = "data/processed_housing.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        X = df.drop(columns=["MedHouseVal"])
        y = df["MedHouseVal"]
    else:
        housing = fetch_california_housing(as_frame=True)
        X = housing.data
        y = housing.target
    return train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train XGBoost & CatBoost and compare their R² scores
def train_gradient_boosters(X_train, y_train, X_test, y_test):
    print("Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    print(f"  -> XGBoost  | R²: {r2_score(y_test, xgb_preds):.4f} | MAE: {mean_absolute_error(y_test, xgb_preds):.4f}")

    print("Training CatBoost...")
    cat = CatBoostRegressor(
        iterations=600,
        learning_rate=0.05,
        depth=6,
        verbose=0,
        random_seed=42
    )
    cat.fit(X_train, y_train)
    cat_preds = cat.predict(X_test)
    print(f"  -> CatBoost | R²: {r2_score(y_test, cat_preds):.4f} | MAE: {mean_absolute_error(y_test, cat_preds):.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb, "models/xgb_model.pkl")
    joblib.dump(cat, "models/catboost_model.pkl")
    return xgb

# 3. Generate SHAP Waterfall Plot + Plain-English Breakdown
def generate_shap_explanation(model, X_test, sample_index=0):

    # Print the exact row and all 8 columns picked from the dataset
    print("\n--- SELECTED ROW & ALL 8 COLUMNS FROM DATASET ---")
    print(X_test.iloc[[sample_index]].to_string())
    print("-------------------------------------------------\n")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    # Save Waterfall Plot (for Dec 05 milestone)
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[sample_index], show=False)
    plt.title(f"SHAP Valuation Breakdown — Sample Property #{sample_index}", fontsize=12, pad=14)
    plt.tight_layout()
    plot_path = "shap_waterfall.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[SUCCESS] Waterfall plot saved to: {os.path.abspath(plot_path)}")

    # Generate Plain-Terms Explanation (Task #3)
    base_price = shap_values[sample_index].base_values * 100_000
    final_price = (shap_values[sample_index].base_values + shap_values[sample_index].values.sum()) * 100_000
    impacts = pd.Series(shap_values[sample_index].values * 100_000, index=X_test.columns)
    sorted_impacts = impacts.reindex(impacts.abs().sort_values(ascending=False).index)

    print("\n================ PLAIN-TERMS VALUATION BREAKDOWN ================")
    print(f"Market Baseline Price : ${base_price:,.2f}")
    print(f"Predicted Home Price  : ${final_price:,.2f}")
    print("-----------------------------------------------------------------")
    for feature, dollar_impact in sorted_impacts.head(5).items():
        val = X_test.iloc[sample_index][feature]
        effect = "added" if dollar_impact > 0 else "subtracted"
        print(f"• {feature} (value: {val:.2f}) {effect} ${abs(dollar_impact):,.2f}")
    print("=================================================================")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_dataset()
    best_model = train_gradient_boosters(X_train, y_train, X_test, y_test)
    generate_shap_explanation(best_model, X_test, sample_index=29)