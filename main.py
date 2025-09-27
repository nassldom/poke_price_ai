# main.py
import os
import pandas as pd
from catboost import CatBoostRegressor, Pool

# Wir nutzen die Normalisierung + Mappings aus helper.py
from helper import (
    extract_card_name_features,  # Name -> {prefix, suffix, trainer, pokemon[]}
    infer_set_from_id,           # ID -> set-code
    load_set_years,              # set-code -> Jahr
)

MODEL_PATH = "catboost_model.cbm"

# Feature-Layout exakt wie im Training (Reihenfolge wichtig!)
FEATURE_COLS = [
    "Prefix", "Suffix", "Trainer", "Pokemon",
    "ID", "SeltenheitCode", "Jahr", "Set", "Sprache", "Holo"
]
CAT_COLS = [
    "Prefix", "Suffix", "Trainer", "Pokemon",
    "ID", "SeltenheitCode", "Set", "Sprache", "Holo"
]
NUM_COLS = ["Jahr"]


def build_feature_row(name: str, card_id: str, seltenheit_code: str, sprache: str, holo: str) -> pd.DataFrame:
    """Baut aus Minimal-Eingabe das vollständige Feature-Row wie im Training."""
    # 1) Name normalisieren -> Prefix/Suffix/Trainer/Pokemon
    nf = extract_card_name_features(name or "")
    prefix = (nf.get("prefix") or "none").strip().lower()
    suffix = (nf.get("suffix") or "none").strip().lower()
    trainer = (nf.get("trainer") or "none").strip().lower()
    # Pokemon war im Training kategorisch als String (nicht Liste). Wir joinen robust:
    pokelist = nf.get("pokemon") or []
    if isinstance(pokelist, list):
        pokemon = " & ".join([str(p).strip().lower() for p in pokelist]) or "none"
    else:
        pokemon = str(pokelist).strip().lower() or "none"

    # 2) Set aus ID ableiten + Jahr mappen
    set_code = infer_set_from_id(card_id or "") or "unknown"
    set_code = set_code.strip().lower() or "unknown"

    years = load_set_years()
    jahr = years.get(set_code, 0)
    try:
        jahr = int(jahr) if pd.notna(jahr) else 0
    except Exception:
        jahr = 0

    # 3) restliche Eingaben säubern
    seltenheit_code = (seltenheit_code or "r").strip().lower()
    sprache = (sprache or "unknown").strip().lower()
    holo = (holo or "normal").strip().lower()

    row = {
        "Prefix": prefix,
        "Suffix": suffix,
        "Trainer": trainer,
        "Pokemon": pokemon,
        "ID": (card_id or "").strip().lower(),
        "SeltenheitCode": seltenheit_code,
        "Jahr": jahr,
        "Set": set_code,
        "Sprache": sprache,
        "Holo": holo,
    }

    df = pd.DataFrame([row], columns=FEATURE_COLS)

    # Typen wie im Training: Cat -> string "none", Num -> 0
    for c in CAT_COLS:
        df[c] = df[c].fillna("none").astype(str)
    for c in NUM_COLS:
        df[c] = df[c].fillna(0).astype(int)
    return df


def ask_minimal_inputs():
    print("Gib die Merkmale ein:")
    name = input("Name: ").strip()
    card_id = input("ID (z.B. base1-4): ").strip()
    selten = input("SeltenheitCode (z.B. c/u/r/ur/ir/sir/hr/...): ").strip().lower()
    sprache = input("Sprache (z.B. de/en/jp/eu) [Enter=eu]: ").strip().lower() or "eu"
    holo = input("Holo (normal/holo/reverse/fullart/rainbow/gold) [Enter=normal]: ").strip().lower() or "normal"
    return name, card_id, selten, sprache, holo


def main():
    # 1) Modell laden (Regressor!)
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Modelldatei nicht gefunden: {MODEL_PATH}. Bitte vorher model.py ausführen, um das Modell zu trainieren/speichern.")

    model = CatBoostRegressor()
    model.load_model(MODEL_PATH)

    # 2) Eingabe (nur noch 5 Felder)
    print("=== Pokemonkarten Preisvorhersage (CatBoost) ===")
    print("Nötige Eingaben: Name, ID, SeltenheitCode, Sprache, Holo")
    name, card_id, selten, sprache, holo = ask_minimal_inputs()

    # 3) Features automatisch ableiten
    X_row = build_feature_row(name, card_id, selten, sprache, holo)

    # 4) Vorhersage: Pool mit Cat-Features wie im Training
    pool = Pool(X_row, cat_features=CAT_COLS)
    pred = float(model.predict(pool)[0])

    print("\n--- Eingabe → abgeleitete Features ---")
    for k in FEATURE_COLS:
        print(f"{k:>14}: {X_row.iloc[0][k]}")
    print(f"\nGeschätzter Preis: {pred:.2f} €")


if __name__ == "__main__":
    main()
