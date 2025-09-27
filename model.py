import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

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
for c in num_cols:
    X[c] = X[c].fillna(0)
for col in cat_cols:
    X[col] = X[col].fillna("none").astype(str)

# param_grid = {
#     "depth": [6, 8, 10, 12],
#     "iterations": [700, 1000, 1500],
#     "learning_rate": [0.05, 0.03, 0.01],
#     "l2_leaf_reg": [3, 5, 7, 9],
#     "min_data_in_leaf": [16, 32, 48],
# }

# samples = list(ParameterSampler(param_grid, n_iter=8, random_state=42))
# best_score = float("inf")
# best_params = None

# for params in samples:
#     model = CatBoostRegressor(
#         **params,
#         eval_metric="MAE",
#         cat_features=cat_cols,
#         task_type="GPU",
#         random_state=42,
#         verbose=0
#     )
#     cv = KFold(n_splits=5, shuffle=True, random_state=42)
#     mae_scores, mse_scores, rmse_scores, r2_scores = [], [], [], []
#     preds_all, idx_all = [], []
#     for train_idx, val_idx in cv.split(X):
#         train_pool = Pool(X.iloc[train_idx], y_raw.iloc[train_idx], cat_features=cat_cols)
#         val_pool = Pool(X.iloc[val_idx], y_raw.iloc[val_idx], cat_features=cat_cols)
#         model.fit(train_pool, eval_set=val_pool, use_best_model=True)
#         preds = model.predict(val_pool)
#         true  = y_raw.iloc[val_idx]
#         mae  = mean_absolute_error(true, preds)
#         mse  = mean_squared_error(true, preds)
#         rmse = np.sqrt(mse)
#         r2   = r2_score(true, preds)
#         mae_scores.append(mae)
#         mse_scores.append(mse)
#         rmse_scores.append(rmse)
#         r2_scores.append(r2)
#         preds_all.append(pd.DataFrame({
#             "idx": val_idx,
#             "true": true.values,
#             "pred": preds,
#         }))
#     score = pd.Series(mae_scores).mean()
#     print(f"Test mit {params}: MAE={score:.2f}, RMSE={np.mean(rmse_scores):.2f}, R²={np.mean(r2_scores):.3f}")
#     if score < best_score:
#         best_score = score
#         best_params = params
#         best_preds = pd.concat(preds_all, ignore_index=True)

# print("Beste Parameter:", best_params)
best_params = {
    "depth": 12,
    "iterations": 1500,
    "learning_rate": 0.05,
    "l2_leaf_reg": 7,
    "min_data_in_leaf": 16,
}
# Fehleranalyse auf Gesamtmodell
# Gesamtdaten fitten
model = CatBoostRegressor(
    **best_params,
    eval_metric="MAE",
    cat_features=cat_cols,
    task_type="GPU",
    random_state=42,
    verbose=0
)
pool = Pool(data=X, label=y_raw, cat_features=cat_cols)
model.fit(pool)

preds = model.predict(X)
data['pred'] = preds
data['abs_error'] = abs(preds - y_raw)
bins = [0, 5, 10, 20, 50, 100, 500, 10000]
labels = ['0-5', '5-10', '10-20', '20-50', '50-100', '100-500', '500+']
data['price_bucket'] = pd.cut(data['Preis'], bins=bins, labels=labels)

model.save_model("catboost_model.cbm")

print("\nMAE nach SeltenheitCode:")
print(data.groupby('SeltenheitCode')['abs_error'].mean().sort_values())

print("\nMAE nach Preisbereich:")
print(data.groupby('price_bucket')['abs_error'].mean())

print("\nMAE nach Set:")
print(data.groupby('Set')['abs_error'].mean().sort_values()[:10]) # Top10 Sets

# Visualisierung (optional)
plt.figure(figsize=(10,5))
plt.hist(data['abs_error'], bins=50)
plt.title('Fehlerverteilung (Abs Error)')
plt.xlabel('Absoluter Fehler')
plt.ylabel('Anzahl Karten')
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x='SeltenheitCode', y='abs_error')
plt.title('Boxplot: Fehler pro Seltenheit')
plt.show()

importances = model.get_feature_importance()
plt.barh(feature_cols, importances)
plt.title('Feature Importances')
plt.show()

print("\nWorst 10 Fehler im Datensatz:")
print(data.sort_values('abs_error', ascending=False).head(10)[['Name','Set','SeltenheitCode','Preis','pred','abs_error']])
