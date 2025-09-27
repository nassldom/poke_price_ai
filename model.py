# CatBoost implementation
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold, cross_val_score, ParameterSampler
import os

def load_data():
    for p in ["data/training_data.csv"]:
        if os.path.exists(p):
            return pd.read_csv(p), p
    raise FileNotFoundError("Keine CSV gefunden. Erwartet: data/training_data.csv oder data.csv")

def pick_price_column(df: pd.DataFrame) -> str:
    prefs = ["Preis"]
    for c in prefs:
        if c in df.columns and df[c].notna().any():
            return c
    raise ValueError("Keine geeignete Preis-Spalte gefunden.")

# Daten laden & Feature-Spalten definieren
data, used_path = load_data()
price_col = pick_price_column(data)
y_raw = data[price_col].astype(float)

feature_cols = ["Prefix", "Suffix", "Trainer", "Pokemon", "ID", "SeltenheitCode", "Jahr", "Set", "Sprache", "Holo"]
X = data[feature_cols].copy()

cat_cols = ["Prefix", "Suffix", "Trainer", "Pokemon", "ID", "SeltenheitCode", "Set", "Sprache", "Holo"]
num_cols = ["Jahr"]

# Fehlende Werte auffüllen (CatBoost kann mit NaN umgehen, aber ggf. trotzdem sinnvoll)
for c in num_cols:
    X[c] = X[c].fillna(0)
for col in cat_cols:
    X[col] = X[col].fillna("none").astype(str)

param_grid = {
    "depth": [6, 8, 10, 12],
    "iterations": [700, 1000, 1500],
    "learning_rate": [0.05, 0.03, 0.01],
    "l2_leaf_reg": [3, 5, 7, 9],
    "min_data_in_leaf": [16, 32, 48],
}

samples = list(ParameterSampler(param_grid, n_iter=8, random_state=42))
best_score = float("inf")
best_params = None

for params in samples:
    model = CatBoostRegressor(
        **params,
        eval_metric="MAE",
        cat_features=cat_cols,
        task_type="GPU",
        random_state=42,
        verbose=0
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    mae_scores = []
    for train_idx, val_idx in cv.split(X):
        train_pool = Pool(X.iloc[train_idx], y_raw.iloc[train_idx], cat_features=cat_cols)
        val_pool = Pool(X.iloc[val_idx], y_raw.iloc[val_idx], cat_features=cat_cols)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        preds = model.predict(val_pool)
        mae = (abs(preds - y_raw.iloc[val_idx])).mean()
        mae_scores.append(mae)
    score = pd.Series(mae_scores).mean()
    print(f"Test mit {params}: MAE={score:.2f}")
    if score < best_score:
        best_score = score
        best_params = params

print("Beste Parameter:", best_params)

# # CatBoostRegressor mit GPU nutzen
# model = CatBoostRegressor(
#     iterations=1000,
#     learning_rate=0.05,
#     depth=8,
#     eval_metric="MAE",
#     task_type="GPU", # falls CUDA korrekt installiert!
#     random_state=42,
#     verbose=200
# )

# # CatBoost braucht die Namen der Kategorie-Spalten
# pool = Pool(data=X, label=y_raw, cat_features=cat_cols)

# # Cross-Validation (analog zu sklearn)
# cv = KFold(n_splits=5, shuffle=True, random_state=42)
# mae_scores = []
# for train_idx, val_idx in cv.split(X):
#     train_pool = Pool(X.iloc[train_idx], y_raw.iloc[train_idx], cat_features=cat_cols)
#     val_pool   = Pool(X.iloc[val_idx],  y_raw.iloc[val_idx],  cat_features=cat_cols)
#     model.fit(train_pool, eval_set=val_pool, use_best_model=True)
#     preds = model.predict(val_pool)
#     mae = (abs(preds - y_raw.iloc[val_idx])).mean()
#     mae_scores.append(mae)
# print(f"CatBoostRegressor → CV5 MAE: Mittel={float(pd.Series(mae_scores).mean()):.2f} €, Std={float(pd.Series(mae_scores).std()):.2f}, Folds={list(pd.Series(mae_scores).round(2))}")

# # Gesamtdaten fitten
# model.fit(pool)

# model.save_model("poke_catboost.cbm")
