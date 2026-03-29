"""
HouseVue model training pipeline.

Trains and evaluates multiple regression models, then serialises the best
performer as model.pkl for use by app.py.

Run locally with:
    python train_model.py
"""

from pathlib import Path
import logging
import os
import warnings

import joblib
import kagglehub
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

np.random.seed(42)

FEATURE_COLS = ["area", "bedrooms", "bathrooms", "floors", "condition", "yr_built", "location"]
NUM_COLS = ["area", "bedrooms", "bathrooms", "floors", "condition", "yr_built"]
CAT_COLS = ["location"]
TARGET_COL = "price"


def generate_synthetic_data(n_samples: int = 6000) -> pd.DataFrame:
    log.info("Generating synthetic US dataset (%d samples)...", n_samples)

    locations = ["Downtown", "Suburbs", "Countryside", "Industrial", "Beachfront"]
    location_multiplier = {
        "Downtown": 1.8,
        "Suburbs": 1.2,
        "Countryside": 0.8,
        "Industrial": 0.6,
        "Beachfront": 2.5,
    }

    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "area": rng.lognormal(mean=np.log(2000), sigma=0.4, size=n_samples).astype(float),
            "bedrooms": rng.integers(1, 8, n_samples).astype(float),
            "bathrooms": rng.integers(1, 6, n_samples).astype(float),
            "floors": rng.integers(1, 4, n_samples).astype(float),
            "condition": rng.integers(1, 6, n_samples).astype(float),
            "yr_built": rng.integers(1900, 2024, n_samples).astype(float),
            "location": rng.choice(locations, n_samples),
        }
    )

    df.loc[rng.choice(n_samples, int(n_samples * 0.02), replace=False), "area"] = np.nan
    df.loc[rng.choice(n_samples, int(n_samples * 0.01), replace=False), "bedrooms"] = np.nan

    area = df["area"].fillna(2000)
    bedrooms = df["bedrooms"].fillna(3)
    age = np.maximum(0, (2024 - df["yr_built"]) ** 1.1 * 100)

    base_price = (
        100_000
        + (area**1.1) * (bedrooms**0.5) * 50
        + df["bathrooms"] * 20_000
        + df["floors"] * 15_000
        + (df["condition"] ** 1.5) * 10_000
        - age
    ) * df["location"].map(location_multiplier)

    noise = rng.normal(0, base_price * 0.15)
    df["price"] = np.maximum(50_000, base_price + noise).astype(int)

    log.info(
        "Synthetic US data ready - price range: $%s to $%s",
        f"{df['price'].min():,}",
        f"{df['price'].max():,}",
    )
    return df


def generate_synthetic_india_data(n_samples: int = 4000) -> pd.DataFrame:
    log.info("Generating synthetic India dataset (%d samples)...", n_samples)
    inr_to_usd = 1 / 83.2

    cities = [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
        "Pune", "Kolkata", "Ahmedabad", "Surat", "Jaipur",
        "Noida", "Gurugram", "Navi Mumbai", "Thane", "Kochi",
        "Indore", "Chandigarh", "Lucknow", "Vadodara", "Coimbatore",
    ]
    city_multiplier = {
        "Mumbai": 3.2,
        "Delhi": 2.8,
        "Gurugram": 2.6,
        "Navi Mumbai": 2.4,
        "Bangalore": 2.5,
        "Hyderabad": 2.1,
        "Pune": 2.0,
        "Chennai": 1.9,
        "Thane": 1.8,
        "Noida": 1.7,
        "Kolkata": 1.5,
        "Kochi": 1.6,
        "Ahmedabad": 1.4,
        "Surat": 1.3,
        "Chandigarh": 1.5,
        "Jaipur": 1.3,
        "Lucknow": 1.2,
        "Indore": 1.2,
        "Vadodara": 1.1,
        "Coimbatore": 1.2,
    }

    rng = np.random.default_rng(99)
    location = rng.choice(cities, n_samples)
    area = rng.lognormal(mean=np.log(900), sigma=0.35, size=n_samples).astype(float)
    bedrooms = rng.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.35, 0.35, 0.15, 0.05]).astype(float)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n_samples), 1, 5).astype(float)
    floors = rng.integers(1, 4, n_samples).astype(float)
    condition = rng.integers(2, 6, n_samples).astype(float)
    year_built = rng.integers(1980, 2024, n_samples).astype(float)

    age_discount = np.maximum(0, (2024 - year_built) * 0.005)
    base_inr = (
        2_500_000
        + area * 4_500
        + bedrooms * 300_000
        + bathrooms * 150_000
        + condition * 200_000
    ) * np.array([city_multiplier[city] for city in location]) * (1 - age_discount)

    noise = rng.normal(0, base_inr * 0.12)
    price_inr = np.maximum(500_000, base_inr + noise)
    price_usd = (price_inr * inr_to_usd).astype(int)

    df = pd.DataFrame(
        {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floors": floors,
            "condition": condition,
            "yr_built": year_built,
            "location": location,
            "price": price_usd,
        }
    )

    log.info(
        "Synthetic India data ready - price range: Rs %s to Rs %s (USD equivalent)",
        f"{int(price_inr.min() / 1e5):.0f}L",
        f"{int(price_inr.max() / 1e7):.1f}Cr",
    )
    return df


def _safe_col(lowercase_map: dict[str, str], *candidates: str):
    for candidate in candidates:
        if candidate in lowercase_map:
            return lowercase_map[candidate]
    return None


def _load_us_dataset() -> tuple[pd.DataFrame | None, str]:
    try:
        path = kagglehub.dataset_download("shree1992/housedata")
        csv_files = [file for file in os.listdir(path) if file.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError("No CSV file found in Kaggle dataset.")

        raw = pd.read_csv(os.path.join(path, csv_files[0]))
        lower_columns = {column.lower(): column for column in raw.columns}

        rename_map: dict[str, str] = {}
        candidates = [
            (_safe_col(lower_columns, "sqft_living", "area"), "area"),
            (_safe_col(lower_columns, "bedrooms", "bed"), "bedrooms"),
            (_safe_col(lower_columns, "bathrooms", "bath"), "bathrooms"),
            (_safe_col(lower_columns, "floors"), "floors"),
            (_safe_col(lower_columns, "condition"), "condition"),
            (_safe_col(lower_columns, "yr_built", "yearbuilt"), "yr_built"),
            (_safe_col(lower_columns, "price"), "price"),
            (_safe_col(lower_columns, "city", "zipcode"), "location"),
        ]
        for source, target in candidates:
            if source and target not in rename_map.values():
                rename_map[source] = target

        df = raw.rename(columns=rename_map)
        required_columns = ["area", "bedrooms", "bathrooms", "price"]
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required US columns: {missing}")

        if "location" not in df.columns:
            df["location"] = "Unknown"
        if "floors" not in df.columns:
            df["floors"] = 1.0
        if "condition" not in df.columns:
            df["condition"] = 3.0
        if "yr_built" not in df.columns:
            df["yr_built"] = 2000.0

        df = df[FEATURE_COLS + [TARGET_COL]].copy()
        df["location"] = df["location"].astype(str).fillna("Unknown")
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
        df["area"] = pd.to_numeric(df["area"], errors="coerce")
        df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
        df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
        df = df.dropna(subset=[TARGET_COL, "area", "bedrooms", "bathrooms"])

        log.info("US Kaggle data loaded: %d rows", len(df))
        return df, "Real-world (Kaggle US)"
    except Exception as exc:
        log.warning("US Kaggle download failed (%s).", exc)
        return None, ""


def _load_india_dataset() -> tuple[pd.DataFrame | None, str]:
    inr_to_usd = 1 / 83.2

    try:
        path = kagglehub.dataset_download("ruchi798/housing-prices-in-metropolitan-areas-of-india")
        csv_files = [file for file in os.listdir(path) if file.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError("No CSV file found in Indian Kaggle dataset.")

        raw = pd.read_csv(os.path.join(path, csv_files[0]))
        lower_columns = {column.lower(): column for column in raw.columns}
        log.info("Indian dataset columns: %s", list(raw.columns))

        rename_map: dict[str, str] = {}
        candidates = [
            (_safe_col(lower_columns, "area", "super_area", "carpet_area", "size"), "area"),
            (_safe_col(lower_columns, "bedrooms", "bhk", "bedroom", "bed"), "bedrooms"),
            (_safe_col(lower_columns, "bathrooms", "bathroom", "bath"), "bathrooms"),
            (_safe_col(lower_columns, "price", "price_in_lakhs", "total_price"), "price"),
            (_safe_col(lower_columns, "city", "location", "locality"), "location"),
            (_safe_col(lower_columns, "floor", "floors", "total_floors"), "floors"),
            (_safe_col(lower_columns, "age", "property_age", "yr_built", "year"), "yr_built"),
        ]
        for source, target in candidates:
            if source and target not in rename_map.values():
                rename_map[source] = target

        df = raw.rename(columns=rename_map)
        required_columns = ["area", "bedrooms", "price"]
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required Indian columns: {missing}")

        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df.dropna(subset=["price"])

        median_price = df["price"].median()
        if median_price < 50_000:
            log.info("Detected Indian price values in lakhs (median=%.1f). Converting to INR.", median_price)
            df["price"] = df["price"] * 100_000

        df["price"] = (df["price"] * inr_to_usd).astype(int)
        df["area"] = pd.to_numeric(df["area"], errors="coerce")
        df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")

        if "bathrooms" not in df.columns:
            df["bathrooms"] = df.get("bedrooms", 2)
        if "floors" not in df.columns:
            df["floors"] = 1.0
        if "condition" not in df.columns:
            df["condition"] = 3.0
        if "yr_built" not in df.columns:
            df["yr_built"] = 2005.0
        if "location" not in df.columns:
            df["location"] = "India"

        df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
        df["floors"] = pd.to_numeric(df["floors"], errors="coerce")
        df["condition"] = pd.to_numeric(df["condition"], errors="coerce")
        df["yr_built"] = pd.to_numeric(df["yr_built"], errors="coerce")

        if df["area"].median() < 500:
            log.info("Detected Indian area values in square metres. Converting to square feet.")
            df["area"] = df["area"] * 10.764

        df = df[FEATURE_COLS + [TARGET_COL]].copy()
        df["location"] = df["location"].astype(str).str.strip().str.title()
        df = df.dropna(subset=["area", "bedrooms", "bathrooms", "price"])
        df = df[(df["price"] > 1_000) & (df["area"] > 100)]

        log.info("Indian Kaggle data loaded: %d rows", len(df))
        return df, "Real-world (Kaggle India)"
    except Exception as exc:
        log.warning("India Kaggle download failed (%s). Using synthetic Indian data.", exc)
        return generate_synthetic_india_data(), "Synthetic India"


def retrieve_dataset() -> tuple[pd.DataFrame, str, bool]:
    log.info("Loading datasets...")

    us_df, us_source = _load_us_dataset()
    if us_df is None:
        log.info("Falling back to synthetic US data.")
        us_df = generate_synthetic_data()
        us_source = "Synthetic US"

    india_df, india_source = _load_india_dataset()
    has_india_data = india_df is not None and not india_df.empty

    if has_india_data:
        combined = pd.concat([us_df, india_df], ignore_index=True)
        source = f"{us_source} + {india_source}"
        log.info("Combined dataset: %d rows (%d US + %d India)", len(combined), len(us_df), len(india_df))
    else:
        combined = us_df
        source = us_source

    combined = combined.dropna(subset=["price", "area"])
    combined = combined[(combined["price"] > 500) & (combined["area"] > 50)]
    combined[TARGET_COL] = combined[TARGET_COL].astype(int)

    return combined, source, has_india_data


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ]
    )


def resolve_feature_importances(pipeline: Pipeline) -> dict[str, float]:
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_features = encoder.get_feature_names_out(CAT_COLS)
        all_features = NUM_COLS + list(cat_features)

        regressor = pipeline.named_steps["regressor"]
        if hasattr(regressor, "feature_importances_"):
            importances = regressor.feature_importances_
        elif hasattr(regressor, "coef_"):
            importances = np.abs(regressor.coef_)
        else:
            return {}

        grouped = {feature: 0.0 for feature in NUM_COLS + CAT_COLS}
        for feature_name, importance in zip(all_features, importances):
            if feature_name in NUM_COLS:
                grouped[feature_name] += importance
                continue
            if feature_name.startswith("location_"):
                grouped["location"] += importance

        max_value = max(grouped.values(), default=1.0)
        if max_value <= 0:
            return {}
        return {key: value / max_value for key, value in grouped.items()}
    except Exception as exc:
        log.warning("Feature importance extraction failed: %s", exc)
        return {}


def define_models() -> dict[str, object]:
    return {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            max_depth=6,
            random_state=42,
        ),
    }


def train_and_evaluate(
    models: dict[str, object],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv: KFold,
    preprocessor: ColumnTransformer,
) -> dict:
    results = {}
    for name, estimator in models.items():
        try:
            log.info("Training: %s", name)
            pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
            cv_scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="r2", n_jobs=1)
            pipeline.fit(x_train, y_train)
            predictions = pipeline.predict(x_test)

            results[name] = {
                "CV R2": float(cv_scores.mean()),
                "Test R2": float(r2_score(y_test, predictions)),
                "MAE": float(mean_absolute_error(y_test, predictions)),
                "pipeline": pipeline,
            }
            log.info(
                "  CV R2=%.4f  Test R2=%.4f  MAE=$%s",
                results[name]["CV R2"],
                results[name]["Test R2"],
                f"{results[name]['MAE']:,.0f}",
            )
        except Exception as exc:
            log.warning("Skipping %s because training failed: %s", name, exc)
    return results


def tune_best_model(
    name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, Pipeline, float, float, float]:
    log.info("Tuning: %s", name)

    if "Random Forest" in name:
        param_grid = {
            "regressor__n_estimators": [100, 200, 300],
            "regressor__max_depth": [15, 20, 30, None],
            "regressor__min_samples_leaf": [1, 2, 4],
        }
    elif "HistGradientBoosting" in name:
        param_grid = {
            "regressor__max_iter": [200, 300, 400],
            "regressor__learning_rate": [0.05, 0.08, 0.1],
            "regressor__max_depth": [4, 5, 6, 8],
        }
    elif "Gradient Boosting" in name:
        param_grid = {
            "regressor__n_estimators": [200, 300, 400],
            "regressor__learning_rate": [0.05, 0.08, 0.1],
            "regressor__max_depth": [4, 5, 6, 8],
        }
    else:
        log.info("No tuning grid for %s. Using base model.", name)
        predictions = pipeline.predict(x_test)
        return (
            name,
            pipeline,
            float(r2_score(y_test, predictions)),
            float(mean_absolute_error(y_test, predictions)),
            float(r2_score(y_test, predictions)),
        )

    search = RandomizedSearchCV(
        pipeline,
        param_grid,
        n_iter=12,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=1,
        verbose=0,
    )
    search.fit(x_train, y_train)
    best_estimator = search.best_estimator_
    predictions = best_estimator.predict(x_test)
    tuned_name = f"{name} (Tuned)"
    tuned_r2 = float(r2_score(y_test, predictions))
    tuned_mae = float(mean_absolute_error(y_test, predictions))

    log.info(
        "Tuned CV R2=%.4f  Test R2=%.4f  MAE=$%s",
        search.best_score_,
        tuned_r2,
        f"{tuned_mae:,.0f}",
    )
    return tuned_name, best_estimator, tuned_r2, tuned_mae, float(search.best_score_)


def build_models():
    log.info("=== HouseVue Training Pipeline ===")

    df, source, has_india_data = retrieve_dataset()
    log.info("Dataset source: %s | Rows: %d | India data: %s", source, len(df), has_india_data)

    x = df[FEATURE_COLS]
    y = df[TARGET_COL]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = build_preprocessor()

    log.info("Benchmarking candidate models...")
    all_results = train_and_evaluate(define_models(), x_train, y_train, x_test, y_test, cv, preprocessor)
    if not all_results:
        raise RuntimeError("No candidate models trained successfully.")

    best_name = max(all_results, key=lambda key: (all_results[key]["Test R2"], -all_results[key]["MAE"]))
    log.info("Best model: %s", best_name)

    tuned_name, tuned_pipeline, tuned_r2, tuned_mae, tuned_cv = tune_best_model(
        best_name,
        all_results[best_name]["pipeline"],
        x_train,
        y_train,
        x_test,
        y_test,
    )

    if tuned_r2 > all_results[best_name]["Test R2"]:
        final_name = tuned_name
        final_pipeline = tuned_pipeline
        final_r2 = tuned_r2
        final_mae = tuned_mae
        all_results[tuned_name] = {"CV R2": tuned_cv, "Test R2": tuned_r2, "MAE": tuned_mae}
    else:
        final_name = best_name
        final_pipeline = all_results[best_name]["pipeline"]
        final_r2 = all_results[best_name]["Test R2"]
        final_mae = all_results[best_name]["MAE"]
        log.info("Tuning did not improve. Keeping the base model.")

    log.info("Final model: %s  R2=%.4f  MAE=$%s", final_name, final_r2, f"{final_mae:,.0f}")

    final_predictions = final_pipeline.predict(x_test)
    feature_importances = resolve_feature_importances(final_pipeline)

    clean_comparisons = {
        name: {metric: values[metric] for metric in ("CV R2", "Test R2", "MAE")}
        for name, values in all_results.items()
        if isinstance(values.get("CV R2"), float)
    }

    artifact = {
        "model_pipeline": final_pipeline,
        "model_name": final_name,
        "feature_importances": feature_importances,
        "r2_score": final_r2,
        "mae_score": final_mae,
        "model_comparisons": clean_comparisons,
        "test_actuals": y_test.values,
        "test_predictions": final_predictions,
        "sample_data": df.head(100),
        "dataset_source": source,
        "has_india_data": has_india_data,
        "locations": sorted(df["location"].dropna().unique().tolist()),
    }
    joblib.dump(artifact, MODEL_PATH)
    log.info("Saved %s", MODEL_PATH.name)
    log.info("=== Training complete ===")


if __name__ == "__main__":
    build_models()
