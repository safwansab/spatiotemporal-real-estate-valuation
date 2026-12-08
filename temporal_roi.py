import numpy as np
import pandas as pd


def compute_confidence_interval(rf_model, input_df: pd.DataFrame, point_pred: float) -> tuple[float, float]:
    """
    Computes 90% prediction interval using individual decision tree variance
    if a RandomForestRegressor is available, otherwise uses a +/- 8% fallback band.
    """
    if hasattr(rf_model, "estimators_"):
        tree_preds = np.array([tree.predict(input_df)[0] for tree in rf_model.estimators_])
        std = float(np.std(tree_preds))
        low = max(0.1, point_pred - 1.645 * std)
        high = point_pred + 1.645 * std
        return round(low, 4), round(high, 4)

    return round(point_pred * 0.92, 4), round(point_pred * 1.08, 4)


def forecast_temporal_valuation(
    base_value: float,
    med_inc: float,
    house_age: float,
    years: int = 5,
) -> pd.DataFrame:
    """
    Projects annual property valuation and cumulative ROI based on neighborhood
    income growth momentum and structural age depreciation adjustment.
    """
    # Base annual California real estate appreciation (~4.2%) adjusted by local income & age
    income_boost = np.clip((med_inc - 3.87) * 0.004, -0.012, 0.025)
    age_drag = np.clip((house_age - 28.0) * 0.0003, -0.005, 0.010)
    annual_rate = float(np.clip(0.042 + income_boost - age_drag, 0.015, 0.085))

    rows = []
    for yr in range(0, years + 1):
        projected = base_value * ((1.0 + annual_rate) ** yr)
        roi_pct = ((projected - base_value) / base_value) * 100.0 if base_value > 0 else 0.0
        rows.append(
            {
                "Year": f"Year {yr}" if yr > 0 else "Current",
                "Year_Num": yr,
                "Projected_Value_100k": round(projected, 4),
                "Projected_USD": round(projected * 100_000, 2),
                "Cumulative_ROI_%": round(roi_pct, 2),
                "Annual_Growth_%": round(annual_rate * 100, 2),
            }
        )

    return pd.DataFrame(rows)