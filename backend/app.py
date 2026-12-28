"""
FastAPI backend for the California House Price project.

Put this file in:  mini_proj/backend/app.py
Run from mini_proj: uvicorn backend.app:app --reload
Then open:          http://127.0.0.1:8000
"""
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import io
import math
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import json
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.auth import create_access_token, get_current_user, hash_password, verify_password
from backend.database import SavedValuation, User, get_db, init_db

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent          # mini_proj/
DATA_CSV = ROOT / "california_housing.csv"
BENCH_CSV = ROOT / "model_benchmark_results.csv"
FRONTEND = ROOT / "frontend"

MODEL_FILES = {
    "random_forest": ROOT / "house_price_model.pkl",
    "xgboost": ROOT / "models" / "xgb_model.pkl",
    "catboost": ROOT / "models" / "catboost_model.pkl",
}
TARGET_NAMES = {"median_house_value", "MedHouseVal", "target", "price", "Price"}

# ---------------------------------------------------------------- load data
df = pd.read_csv(DATA_CSV)
TARGET = next((c for c in df.columns if c in TARGET_NAMES), None)
CAT_COLS = [c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) and c != TARGET]
LAT = next((c for c in df.columns if c.lower() == "latitude"), None)
LON = next((c for c in df.columns if c.lower() == "longitude"), None)


def _train_fallback_rf():
    from sklearn.ensemble import RandomForestRegressor
    X_train = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=False)
    y_train = df[TARGET]
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    rf.fit(X_train, y_train)
    return rf


def load_model(path: Path):
    """Loads a .pkl, rebuilding RandomForest if scikit-learn Cython versions differ."""
    try:
        obj = joblib.load(path)
    except TypeError as e:
        if "__cinit__" in str(e) and path.name == "house_price_model.pkl":
            return _train_fallback_rf()
        raise
    if isinstance(obj, dict):
        for key in ("model", "pipeline", "estimator"):
            if key in obj:
                return obj[key]
    return obj


MODELS = {}


def get_model(name: str):
    key = name.lower().strip()
    if key not in MODEL_FILES:
        raise HTTPException(status_code=400, detail=f"Unknown model '{name}'")
    if key not in MODELS:
        MODELS[key] = load_model(MODEL_FILES[key])
    return MODELS[key]


def model_features(model) -> list[str]:
    """Reads the column names the model was trained on."""
    for attr in ("feature_names_in_", "feature_names_"):
        names = getattr(model, attr, None)
        if names is not None and len(names):
            return list(names)
    if hasattr(model, "get_booster"):
        names = model.get_booster().feature_names
        if names:
            return list(names)
    if hasattr(model, "steps"):           # sklearn Pipeline
        return model_features(model.steps[0][1]) or model_features(model.steps[-1][1])
    # fallback: every CSV column except the target
    return [c for c in df.columns if c != TARGET]


FEATURES = {}


def get_features(name: str) -> list[str]:
    key = name.lower().strip()
    if key not in FEATURES:
        FEATURES[key] = model_features(get_model(key))
    return FEATURES[key]


DEFAULT_MODEL = "random_forest" if "random_forest" in MODEL_FILES else next(iter(MODEL_FILES))

# ---------------------------------------------------------------- helpers
def input_schema() -> list[dict]:
    """The fields the frontend form should show (raw CSV columns)."""
    needed = {c for c in df.columns if c != TARGET}
    fields = []
    for col in df.columns:
        if col not in needed:
            continue
        if col in CAT_COLS:
            opts = sorted(df[col].dropna().unique().tolist())
            fields.append({"name": col, "type": "category", "options": opts,
                           "default": df[col].mode()[0]})
        else:
            s = df[col].dropna()
            fields.append({"name": col, "type": "number",
                           "default": round(float(s.median()), 4),
                           "min": round(float(s.min()), 4),
                           "max": round(float(s.max()), 4)})
    return fields


def _clean(s) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def build_row(model_name: str, inputs: dict) -> pd.DataFrame:
    """Turns form values into the exact one-row DataFrame the model expects."""
    feats = get_features(model_name)
    row = {}
    for f in feats:
        if f in inputs:
            val = inputs[f]
            row[f] = val if f in CAT_COLS else float(val)
            continue
        cat = next((c for c in CAT_COLS if f.startswith(c + "_")), None)
        if cat is not None:                       # one-hot column
            row[f] = 1.0 if _clean(f[len(cat) + 1:]) == _clean(inputs.get(cat, "")) else 0.0
        elif f in df.columns:                     # not supplied -> median
            row[f] = float(df[f].median())
        else:                                     # engineered feature we can't rebuild
            row[f] = 0.0
    return pd.DataFrame([row], columns=feats)


def to_dollars(value: float) -> float:
    """sklearn's version of the dataset is in $100,000 units."""
    return value * 100_000 if value < 100 else value


def predict_value(model_name: str, inputs: dict) -> float:
    X = build_row(model_name, inputs)
    raw = float(np.ravel(get_model(model_name).predict(X))[0])
    return to_dollars(raw)


# ---------------------------------------------------------------- API
app = FastAPI(title="Spatio-Temporal and Multimodal Real Estate Valuation Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])
init_db()

class PredictRequest(BaseModel):
    features: dict
    model: str | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "models": list(MODEL_FILES), "rows": len(df)}


@app.get("/api/schema")
def schema():
    return {"fields": input_schema(), "models": list(MODEL_FILES),
            "default_model": DEFAULT_MODEL}


@app.post("/api/predict")
def predict(req: PredictRequest):
    name = (req.model or DEFAULT_MODEL).lower().strip()
    if name not in MODEL_FILES:
        raise HTTPException(400, f"Unknown model '{name}'")
    try:
        price = predict_value(name, req.features)
        all_preds = {m: round(predict_value(m, req.features), 2) for m in MODEL_FILES}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Prediction failed: {e}")
    return {"model": name, "price": round(price, 2), "all_models": all_preds}


@app.post("/api/explain")
def explain(req: PredictRequest):
    """SHAP values: how much each feature pushed the price up or down."""
    name = (req.model or DEFAULT_MODEL).lower().strip()
    shap_name = "xgboost" if name == "random_forest" else name
    try:
        X = build_row(shap_name, req.features)
        model = get_model(shap_name)
        if hasattr(model, "get_cat_feature_indices"):  # CatBoost: built-in SHAP
            from catboost import Pool
            pool = Pool(X, cat_features=model.get_cat_feature_indices())
            out = model.get_feature_importance(pool, type="ShapValues")[0]
            values, base = out[:-1], float(out[-1])
        else:                                          # XGBoost / sklearn trees
            import shap
            sv = shap.TreeExplainer(model)(X)
            values, base = np.ravel(sv.values), float(np.ravel(sv.base_values)[0])
        scale = 100_000 if abs(base) < 100 else 1   # same unit fix as to_dollars
        contribs = []
        for f, v in zip(X.columns, values):
            val = X.iloc[0][f]
            val = val if isinstance(val, str) else round(float(val), 4)
            contribs.append({"feature": f, "value": val,
                             "impact": round(float(v) * scale, 2)})
        contribs.sort(key=lambda d: abs(d["impact"]), reverse=True)
        return {"model": name, "base_value": round(base * scale, 2),
                "contributions": contribs[:10]}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"SHAP explanation failed: {e}")


@app.get("/api/comps")
def comps(lat: float, lon: float, k: int = 5):
    """Nearest comparable houses in the dataset (haversine distance)."""
    if not (LAT and LON):
        raise HTTPException(400, "Dataset has no latitude/longitude columns")
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2, lon2 = np.radians(df[LAT]), np.radians(df[LON])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    dist_km = 6371 * 2 * np.arcsin(np.sqrt(a))
    near = df.assign(distance_km=dist_km).nsmallest(k, "distance_km")
    if TARGET:
        near = near.assign(price=near[TARGET].map(to_dollars))
    near = near.replace({np.nan: None})
    return {"comps": near.round(4).to_dict(orient="records")}


@app.get("/api/roi")
def roi(price: float, years: int = 10, growth: float = 5.0, rent_yield: float = 4.0):
    """Simple appreciation + rental-income projection."""
    rows, value, cum_rent = [], price, 0.0
    for y in range(1, years + 1):
        cum_rent += value * rent_yield / 100
        value *= 1 + growth / 100
        rows.append({"year": y, "value": round(value, 2),
                     "cumulative_rent": round(cum_rent, 2),
                     "roi_pct": round((value - price + cum_rent) / price * 100, 2)})
    return {"projection": rows}


@app.get("/api/benchmark")
def benchmark():
    if not BENCH_CSV.exists():
        return {"rows": []}
    b = pd.read_csv(BENCH_CSV).replace({np.nan: None})
    return {"rows": b.to_dict(orient="records")}


@app.get("/api/image/{name}")
def image(name: str):
    allowed = {"model_comparison.png", "shap_waterfall.png"}
    if name not in allowed or not (ROOT / name).exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(ROOT / name)


# ---------------------------------------------------------------- property images
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BYTES = 10 * 1024 * 1024          # 10 MB per photo

# Optional: use your own multimodal_vision.py if it has one of these functions
sys.path.insert(0, str(ROOT))
try:
    import multimodal_vision as _vision
    VISION_FN = next(
        (
            getattr(_vision, n)
            for n in ("evaluate_property_image", "analyze_image", "predict_image", "analyze", "predict")
            if callable(getattr(_vision, n, None))
        ),
        None,
    )
except Exception as e:  # noqa: BLE001
    print(f"[info] multimodal_vision not used: {e}")
    VISION_FN = None


def analyze_image(path: Path) -> dict:
    """Basic photo info + your vision model's output (if available)."""
    info = {}
    try:
        with Image.open(path) as im:
            info.update(width=im.width, height=im.height)
            small = im.convert("L").resize((64, 64))
            info["brightness"] = round(float(np.asarray(small).mean()) / 255 * 100, 1)
    except Exception:  # noqa: BLE001
        pass
    if VISION_FN:
        try:
            result = VISION_FN(str(path))
            info["vision"] = result if isinstance(result, (dict, list, str, int, float)) else str(result)
        except Exception as e:  # noqa: BLE001
            info["vision_error"] = str(e)
    return info


def image_record(path: Path) -> dict:
    return {"name": path.name, "url": f"/uploads/{path.name}",
            "size_kb": round(path.stat().st_size / 1024, 1)}


@app.post("/api/images")
async def upload_images(files: list[UploadFile] = File(...)):
    saved = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"{f.filename}: only JPG, PNG or WEBP allowed")
        data = await f.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(400, f"{f.filename}: larger than 10 MB")
        try:                                   # make sure it really is an image
            Image.open(io.BytesIO(data)).verify()
        except Exception:  # noqa: BLE001
            raise HTTPException(400, f"{f.filename}: not a valid image")
        path = UPLOADS / f"{uuid.uuid4().hex}{ext}"
        path.write_bytes(data)
        stry:
            analysis = analyze_image(path)
        except Exception as e:
            raise HTTPException(500, f"Image analysis failed for {f.filename}: {str(e)}")
        saved.append({**image_record(path), "original_name": f.filename, "analysis": analysis})
    return {"images": saved}


@app.get("/api/images")
def list_images():
    files = sorted(UPLOADS.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"images": [image_record(p) for p in files if p.suffix.lower() in ALLOWED_EXT]}


@app.delete("/api/images/{name}")
def delete_image(name: str):
    path = UPLOADS / Path(name).name          # Path(...).name blocks "../" tricks
    if not path.exists():
        raise HTTPException(404, "Image not found")
    path.unlink()
    return {"deleted": name}


app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")

# ---------------------------------------------------------------- auth & dashboard
class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class SaveValuationRequest(BaseModel):
    label: str
    selected_model: str
    predicted_price: float
    all_models: dict = {}
    top_driver: str | None = None
    features: dict


@app.post("/api/auth/register")
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    email = req.email.lower().strip()
    if len(req.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(400, "Email already registered")
    user = User(
        full_name=req.full_name.strip(),
        email=email,
        password_hash=hash_password(req.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user.id, user.email)
    return {"token": token, "user": {"id": user.id, "full_name": user.full_name, "email": user.email}}


@app.post("/api/auth/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    email = req.email.lower().strip()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    token = create_access_token(user.id, user.email)
    return {"token": token, "user": {"id": user.id, "full_name": user.full_name, "email": user.email}}


@app.get("/api/auth/me")
def me(user: User = Depends(get_current_user)):
    return {"id": user.id, "full_name": user.full_name, "email": user.email}


@app.post("/api/valuations")
def save_valuation(
    req: SaveValuationRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    item = SavedValuation(
        user_id=user.id,
        label=req.label.strip() or "California Property",
        selected_model=req.selected_model,
        predicted_price=req.predicted_price,
        rf_price=req.all_models.get("random_forest"),
        xgb_price=req.all_models.get("xgboost"),
        catboost_price=req.all_models.get("catboost"),
        top_driver=req.top_driver,
        features_json=json.dumps(req.features),
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return {"id": item.id, "label": item.label, "predicted_price": item.predicted_price}


@app.get("/api/valuations")
def list_valuations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(SavedValuation)
        .filter(SavedValuation.user_id == user.id)
        .order_by(SavedValuation.created_at.desc())
        .all()
    )
    items = [
        {
            "id": r.id,
            "label": r.label,
            "selected_model": r.selected_model,
            "predicted_price": r.predicted_price,
            "rf_price": r.rf_price,
            "xgb_price": r.xgb_price,
            "catboost_price": r.catboost_price,
            "top_driver": r.top_driver,
            "features": json.loads(r.features_json),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
    avg_price = round(sum(i["predicted_price"] for i in items) / len(items), 2) if items else 0
    max_price = max((i["predicted_price"] for i in items), default=0)
    return {
        "summary": {"count": len(items), "avg_price": avg_price, "max_price": max_price},
        "valuations": items,
    }


@app.delete("/api/valuations/{val_id}")
def delete_valuation(
    val_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = (
        db.query(SavedValuation)
        .filter(SavedValuation.id == val_id, SavedValuation.user_id == user.id)
        .first()
    )
    if not row:
        raise HTTPException(404, "Saved valuation not found")
    db.delete(row)
    db.commit()
    return {"deleted": val_id}
# ---------------------------------------------------------------- frontend
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")