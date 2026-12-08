import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def get_spatial_comps(df: pd.DataFrame, target_lat: float, target_lon: float, predicted_price: float, k: int = 5):
    """Finds the k nearest comparable properties and returns a neighborhood deal verdict."""
    coords_rad = np.radians(df[["Latitude", "Longitude"]].values)
    tree = cKDTree(coords_rad)

    target_rad = np.radians([[target_lat, target_lon]])
    dists_rad, indices = tree.query(target_rad, k=k)

    comps = df.iloc[indices[0]].copy()
    comps["distance_km"] = dists_rad[0] * 6371.0  # Earth radius in km
    comps["price_usd"] = comps["MedHouseVal"] * 100000

    avg_comp_price = comps["price_usd"].mean()
    diff_pct = ((predicted_price - avg_comp_price) / avg_comp_price) * 100

    if diff_pct < -10:
        verdict = "Undervalued Deal"
    elif diff_pct > 10:
        verdict = "Overpriced"
    else:
        verdict = "Fairly Priced"

    return comps, avg_comp_price, verdict