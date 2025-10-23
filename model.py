# model.py
# Trainiert CatBoost auf training_data.csv und speichert catboost_model.cbm
# Erwartete Spalten in training_data.csv:
# Name, ID, SeltenheitCode, Jahr, Preis, Set, Sprache, Holo, (weitere werden ignoriert)

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

# ---------- Helper laden (Fallbacks, falls helper.py fehlt) ----------

def _fallback_extract_card_name_features(name: str) -> dict:
    s = (name or "").strip()
    low = s.lower()
    trainer = "trainer" if "trainer" in low else "none"
    parts = [p for p in s.replace("/", " ").split() if p]
    if len(parts) == 0:
        return {"prefix": "none", "suffix": "none", "trainer": trainer, "pokemon": "none"}
    if len(parts) == 1:
        w = parts[0].lower()
        return {"prefix": w, "suffix": w, "trainer": trainer, "pokemon": w}
    prefix = parts[0].lower()
    suffix = parts[-1].lower()
    pokemon = " ".join(parts[1:-1]).lower() if len(parts) > 2 else parts[0].lower()
    return {"prefix": prefix or "none", "suffix": suffix or "none", "trainer": trainer, "pokemon": pokemon or "none"}

def _fallback_infer_set_from_id(card_id: str) -> str:
    if isinstance(card_id, str) and "-" in card_id:
        return card_id.split("-")[0].strip().lower()
    return "unknown"

def _fallback_load_set_years() -> dict:
    return {}

try:
    from helper import extract_card_name_features, infer_set_from_id, load_set_years  # type: ignore
except Exception:
    extract_card_name_features = _fallback_extract_card_name_features
    infer_set_from_id = _fallback_infer_set_from_id
    load_set_years = _fallback_load_set_years

# ---------- Konfiguration ----------
DATA_PATHS = ["data/training_data.csv", "training_data.csv"]
MODEL_PATH = "catboost_model.cbm"

FEATURE_COLS = [
    "Prefix", "Suffix", "Trainer", "Pokemon",
    "ID", "SeltenheitCode", "Jahr", "Set", "Sprache", "Holo"
]
CAT_COLS = [
    "Prefix", "Suffix", "Trainer", "Pokemon",
    "ID", "SeltenheitCode", "Set", "Sprache", "Holo"
]
NUM_COLS = ["Jahr"]
TARGET_COL = "Preis"

# ---------- Loader ----------

def load_training_data() -> tuple[pd.DataFrame, Path]:
    for p in DATA_PATHS:
        path = Path(p)
        if path.exists():
            # low_memory=False vermeidet DtypeWarning bei gemischten Spalten
            df = pd.read_csv(path, low_memory=False)
            print(f"📄 Trainingsdaten geladen aus: {path} (Zeilen: {len(df)})")
            return df, path
    raise FileNotFoundError(f"Keine CSV gefunden. Erwartet eine der Dateien: {DATA_PATHS}")

def ensure_required_columns(df: pd.DataFrame) -> None:
    must_have = ["Name", "ID", "SeltenheitCode", "Jahr", TARGET_COL, "Set", "Sprache", "Holo"]
    missing = [c for c in must_have if c not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Spalten in training_data: {missing}")

# ---------- Feature-Build ----------

def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    years_map = load_set_years() or {}
    if years_map:
        print(f"Set-Jahre geladen aus Mapping (Anzahl: {len(years_map)})")

    rows = []
    for _, r in df_raw.iterrows():
        name = r.get("Name", "")
        card_id = r.get("ID", "")
        selten = r.get("SeltenheitCode", "r")
        jahr = r.get("Jahr", 0)
        set_code = r.get("Set", "unknown")
        sprache = r.get("Sprache", "eu")
        holo = r.get("Holo", "normal")

        nf = extract_card_name_features(str(name))
        prefix = (nf.get("prefix") or "none").strip().lower()
        suffix = (nf.get("suffix") or "none").strip().lower()
        trainer = (nf.get("trainer") or "none").strip().lower()
        pokemon = nf.get("pokemon")
        if isinstance(pokemon, list):
            pokemon = " & ".join([str(p).strip().lower() for p in pokemon])
        pokemon = (str(pokemon) if pokemon is not None else "none").strip().lower() or "none"

        if not set_code or str(set_code).lower() in ("", "nan", "none", "unknown"):
            set_code = infer_set_from_id(str(card_id)) or "unknown"
        set_code = str(set_code).strip().lower() or "unknown"

        try:
            jahr = int(jahr) if pd.notna(jahr) else 0
        except Exception:
            jahr = int(years_map.get(set_code, 0)) if set_code in years_map else 0

        rows.append({
            "Prefix": prefix,
            "Suffix": suffix,
            "Trainer": trainer,
            "Pokemon": pokemon,
            "ID": str(card_id).strip().lower() if pd.notna(card_id) else "none",
            "SeltenheitCode": str(selten).strip().lower() if pd.notna(selten) else "r",
            "Jahr": jahr,
            "Set": set_code,
            "Sprache": str(sprache).strip().lower() if pd.notna(sprache) else "eu",
            "Holo": str(holo).strip().lower() if pd.notna(holo) else "normal",
        })

    X = pd.DataFrame(rows, columns=FEATURE_COLS)
    for c in CAT_COLS:
        X[c] = X[c].astype(str).fillna("none")
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).astype(int)
    return X

# ---------- Training ----------

def main():
    parser = argparse.ArgumentParser(description="Trainiere CatBoost-Modell für Pokémon-Preise.")
    parser.add_argument("--gpu", action="store_true", help="GPU verwenden (CUDA erforderlich).")
    parser.add_argument("--iterations", type=int, default=1200, help="Anzahl Iterationen (Bäume).")
    parser.add_argument("--lr", type=float, default=0.05, help="Learning Rate.")
    parser.add_argument("--depth", type=int, default=10, help="Baumtiefe.")
    parser.add_argument("--seed", type=int, default=42, help="Zufallssamen.")
    args = parser.parse_args()

    data, used_path = load_training_data()
    ensure_required_columns(data)

    # Zielspalte vorbereiten
    y = pd.to_numeric(data[TARGET_COL], errors="coerce")
    valid_mask = y.notna() & (y > 0)
    data = data.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    # Features
    X = build_features(data)

    # CatBoost-Parameter
    params = dict(
        depth=args.depth,
        iterations=args.iterations,
        learning_rate=args.lr,
        l2_leaf_reg=7,
        min_data_in_leaf=16,
        eval_metric="MAE",
        random_seed=args.seed,
        verbose=True,
    )
    if args.gpu:
        params.update(dict(task_type="GPU", devices="0"))

    model = CatBoostRegressor(**params)
    cat_idx = [X.columns.get_loc(c) for c in CAT_COLS]
    train_pool = Pool(X, y, cat_features=cat_idx)

    print("⏳ Training läuft …")
    model.fit(train_pool)
    model.save_model(MODEL_PATH)
    print(f"✅ Modell gespeichert unter: {MODEL_PATH}")

    # In-Sample Evaluation
    preds = model.predict(train_pool)
    abs_err = np.abs(preds - y.values)

    data_out = data.copy()
    data_out["pred"] = preds
    data_out["abs_error"] = abs_err

    # Preis-Buckets + Auswertung (mit observed=False -> kein FutureWarning)
    price_col = TARGET_COL
    bins = [0, 5, 10, 20, 50, 100, 500, 1e9]
    labels = ["0-5", "5-10", "10-20", "20-50", "50-100", "100-500", "500+"]
    data_out["price_bucket"] = pd.cut(pd.to_numeric(data_out[price_col], errors="coerce"),
                                      bins=bins, labels=labels)

    print("\nMAE gesamt: {:.2f} €".format(abs_err.mean()))

    print("\nMAE nach SeltenheitCode:")
    print(data_out.groupby("SeltenheitCode", observed=False)["abs_error"].mean().sort_values())

    print("\nMAE nach Preisbereich:")
    print(data_out.groupby("price_bucket", observed=False)["abs_error"].mean())

    print("\nMAE nach Set (Top 10):")
    print(data_out.groupby("Set", observed=False)["abs_error"].mean().sort_values().head(10))

    # Ergebnisse speichern
    out_csv = Path(used_path).with_name(Path(used_path).stem + "_train_preds.csv")
    data_out.to_csv(out_csv, index=False)
    print(f"\n💾 Trainingsvorhersagen gespeichert unter: {out_csv}")

if __name__ == "__main__":
    main()