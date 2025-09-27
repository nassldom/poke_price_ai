# main.py
import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import make_scorer, mean_absolute_error
from scipy.stats import randint, uniform

def load_data():
    for p in ["data/training_data.csv", "data.csv", "data/data.csv"]:
        if os.path.exists(p):
            return pd.read_csv(p), p
    raise FileNotFoundError("Keine CSV gefunden. Erwartet: data/training_data.csv oder data.csv")

def pick_price_column(df: pd.DataFrame) -> str:
    prefs = ["trendPrice", "avg7", "avg30", "averageSellPrice", "avg1", "lowPrice", "Preis"]
    for c in prefs:
        if c in df.columns and df[c].notna().any():
            return c
    raise ValueError("Keine geeignete Preis-Spalte gefunden.")

def valid_seltenheit_code(s: str) -> bool:
    return s in {"c","u","r","ur","ir","sir","hr"}

def ask_seltenheit_code():
    while True:
        s = input("Seltenheit (c/u/r/ur/ir/sir/hr) [Enter=r]: ").strip().lower()
        if s == "": s = "r"
        if valid_seltenheit_code(s):
            return s
        print("Bitte gültigen Code eingeben (c/u/r/ur/ir/sir/hr).")

def ask_str(prompt, allowed=None, default="unknown"):
    while True:
        s = input(prompt).strip().lower()
        if s == "":
            return default
        if allowed is None or s in allowed:
            return s
        print("Ungültiger Wert." + (f" Erlaubt: {sorted(allowed)}" if allowed else ""))

def ask_int(prompt, min_val=None, max_val=None, default=None):
    while True:
        s = input(prompt).strip()
        if s == "" and default is not None:
            return default
        if s.lstrip("-").isdigit():
            v = int(s)
            if (min_val is None or v >= min_val) and (max_val is None or v <= max_val):
                return v
        print("Bitte eine gültige Zahl eingeben." +
              (f" min={min_val}" if min_val is not None else "") +
              (f" max={max_val}" if max_val is not None else "") +
              (f" (Enter={default})" if default is not None else ""))

# ===== Daten laden =====
data, used_path = load_data()
print(f"Trainingsdaten: {used_path} (Zeilen: {len(data)})")

price_col = pick_price_column(data)
if price_col != "Preis":
    print(f"Hinweis: Verwende Zielspalte '{price_col}' (statt 'Preis').")
y_raw = data[price_col].astype(float)

required_cols = ["Prefix", "Suffix", "Trainer", "Pokemon", "ID", "SeltenheitCode","Jahr","Set","Sprache","Holo"]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    raise SystemExit(f"Fehlende Spalten in CSV: {missing}\nBitte zuerst 'build_dataset.py' (aktuell) ausführen.")

feature_cols = required_cols.copy()
X = data[feature_cols].copy()

cat_cols = ["Prefix", "Suffix", "Trainer", "Pokemon", "ID", "SeltenheitCode","Set","Sprache","Holo"]
num_cols = ["Jahr"]
for c in num_cols:
    X[c] = X[c].fillna(0)

# OneHotEncoder -> dense (für HistGBR)
ohe_kwargs = {"handle_unknown": "ignore"}
try:
    ohe = OneHotEncoder(sparse_output=False, **ohe_kwargs)
except TypeError:
    ohe = OneHotEncoder(sparse=False, **ohe_kwargs)

preprocess = ColumnTransformer(
    transformers=[
        ("cat", ohe, cat_cols),
        ("num", "passthrough", num_cols),
    ],
    remainder="drop",
)

mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)
cv5 = KFold(n_splits=5, shuffle=True, random_state=42)

# ===== Baseline: Linear Regression =====
lr_pipe = Pipeline([("prep", preprocess), ("reg", LinearRegression())])
lr_ttr  = TransformedTargetRegressor(regressor=lr_pipe, func=np.log1p, inverse_func=np.expm1)
lr_scores = cross_val_score(lr_ttr, X, y_raw, scoring=mae_scorer, cv=cv5, n_jobs=-1)
lr_mae = -lr_scores
print(f"LinearRegression  →  CV5 MAE: Mittel={float(lr_mae.mean()):.2f} €, Std={float(lr_mae.std()):.2f} €, Folds={[round(float(v),2) for v in lr_mae]}")

# ===== HistGBR (tuned) =====
hgb = HistGradientBoostingRegressor(random_state=42)
hgb_pipe = Pipeline([("prep", preprocess), ("reg", hgb)])
hgb_ttr  = TransformedTargetRegressor(regressor=hgb_pipe, func=np.log1p, inverse_func=np.expm1)

from scipy.stats import randint, uniform
hgb_param_dist = {
    "regressor__reg__learning_rate": uniform(0.03, 0.25),
    "regressor__reg__max_leaf_nodes": randint(15, 128),
    "regressor__reg__min_samples_leaf": randint(10, 80),
    "regressor__reg__l2_regularization": uniform(0.0, 1.0),
    "regressor__reg__max_bins": randint(128, 256),
}
from sklearn.model_selection import RandomizedSearchCV
hgb_search = RandomizedSearchCV(
    estimator=hgb_ttr,
    param_distributions=hgb_param_dist,
    n_iter=12,
    scoring=mae_scorer,
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
hgb_search.fit(X, y_raw)
hgb_best = hgb_search.best_estimator_
hgb_best_mae3 = -hgb_search.best_score_
hgb_scores5 = cross_val_score(hgb_best, X, y_raw, scoring=mae_scorer, cv=cv5, n_jobs=-1)
hgb_mae5 = -hgb_scores5
print(f"HistGBR (tuned)  →  CV3 best MAE={hgb_best_mae3:.2f} €,  CV5 MAE: Mittel={float(hgb_mae5.mean()):.2f} €, Std={float(hgb_mae5.std()):.2f} €, Folds={[round(float(v),2) for v in hgb_mae5]}")
print('  Beste Params (HGBR):', {k.split('__reg__')[-1]: v for k, v in hgb_search.best_params_.items()})

# ===== RandomForest (tuned) =====
rf = RandomForestRegressor(random_state=42, n_jobs=-1)
rf_pipe = Pipeline([("prep", preprocess), ("reg", rf)])
rf_ttr  = TransformedTargetRegressor(regressor=rf_pipe, func=np.log1p, inverse_func=np.expm1)

rf_param_dist = {
    "regressor__reg__n_estimators": randint(150, 450),
    "regressor__reg__max_depth": randint(8, 28),
    "regressor__reg__min_samples_leaf": randint(1, 6),
    "regressor__reg__max_features": ["sqrt", "log2", 0.5, None],
}
rf_search = RandomizedSearchCV(
    estimator=rf_ttr,
    param_distributions=rf_param_dist,
    n_iter=12,
    scoring=mae_scorer,
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf_search.fit(X, y_raw)
rf_best = rf_search.best_estimator_
rf_best_mae3 = -rf_search.best_score_
rf_scores5 = cross_val_score(rf_best, X, y_raw, scoring=mae_scorer, cv=cv5, n_jobs=-1)
rf_mae5 = -rf_scores5
print(f"RandomForest (tuned) → CV3 best MAE={rf_best_mae3:.2f} €,  CV5 MAE: Mittel={float(rf_mae5.mean()):.2f} €, Std={float(rf_mae5.std()):.2f} €, Folds={[round(float(v),2) for v in rf_mae5]}")
print('  Beste Params (RF):', {k.split('__reg__')[-1]: v for k, v in rf_search.best_params_.items()})

# ===== Bestes Modell wählen & fitten =====
summary = {
    "LinearRegression": float(lr_mae.mean()),
    "HistGBR (tuned)": float(hgb_mae5.mean()),
    "RandomForest (tuned)": float(rf_mae5.mean()),
}
best_name = min(summary, key=summary.get)
best_model = {"LinearRegression": lr_ttr, "HistGBR (tuned)": hgb_best, "RandomForest (tuned)": rf_best}[best_name]

print("\n=== Modellvergleich (CV5 MAE, kleiner ist besser) ===")
for k, v in summary.items():
    print(f"{k:22s}: {v:.2f} €")
print(f"→ Gewählt: {best_name}")

best_model.fit(X, y_raw)

# # ===== Interaktive Vorhersage =====
# print("\n=== Pokemonkarten Preisvorhersage ===")
# seltenheit_code = ask_seltenheit_code()
# #zustand = ask_str("Zustand (z.B. unknown/nm/lp/mp/hp/dm) [Enter=unknown]: ", default="unknown")
# jahr = ask_int("Erscheinungsjahr des Sets (z.B. 1999; Enter=0): ", min_val=0, max_val=2100, default=0)
# set_code = ask_str("Set-Code (z.B. base1, bw6, dp1) [Enter=unknown]: ", default="unknown")
# sprache = ask_str("Sprache (de/en/jp) [Enter=unknown]: ", default="unknown")
# holo = ask_str("Holo (none/holo/reverse/fullart/rainbow/gold) [Enter=unknown]: ", default="unknown")
# #edition = ask_str("Edition (normal/1st/promo) [Enter=unknown]: ", default="unknown")
# #grading = ask_str("Grading (none/psa10/psa9/…) [Enter=unknown]: ", default="unknown")

# eingabe = pd.DataFrame([{
#     "SeltenheitCode": seltenheit_code,
#     "Jahr": jahr,
#     "Set": set_code,
#     "Sprache": sprache,
#     "Holo": holo,
# }], columns=feature_cols)

# preis_hat = float(best_model.predict(eingabe)[0])
# print(f"\nGeschätzter Preis: {preis_hat:.2f} €")
