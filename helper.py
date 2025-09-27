# build_dataset.py
import json, glob, os, re
import pandas as pd

SET_YEARS_CSV = "data/set_years.csv"
SET_MAPPING_JSON = "data/set_mapping.json"

def map_seltenheit_code(rarity: str) -> str:
    if not isinstance(rarity, str): return "r"
    r = rarity.lower().strip()
    if "special illustration" in r or "sir" in r: return "sir"
    if "illustration" in r or "secret" in r: return "ir"
    if "hyper" in r: return "hr"
    if "rainbow" in r: return "rb"
    if "rare" in r: return "r"
    if "uncommon" in r: return "u"
    if "common" in r: return "c"
    if "trainer gallery" in r: return "tg"
    if "promo" in r: return "p"
    if "ace" in r: return "ace"
    else:
     return "oth"

def map_holo(rarity: str, prices: dict) -> list:
    if not isinstance(rarity, str): return "unknown"
    if not isinstance(prices, dict): return "unknown"
    foiling = []
    r = rarity.lower()
    if "holo" in r: 
        foiling.append("holo")
    else:
        foiling.append("normal")
    for key in prices:
        if key=="reverseHoloLow" and prices[key] is not None:
            foiling.append("reverse")
    return foiling

def infer_set_from_id(card_id: str) -> str:
    if isinstance(card_id, str) and "-" in card_id: return card_id.split("-")[0].lower()
    return "unknown"

def date_from_path(path: str):
    s = path.replace("\\", "/")
    m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    return m.group(1) if m else None

def pick_price(prices: dict):
    if not isinstance(prices, dict): return None
    lowPrice = prices.get("lowPrice")
    if lowPrice is not None and lowPrice > 200:
        lowPrice = 201.99
    reversePrice = prices.get("reverseHoloLow")
    if reversePrice is not None and reversePrice > 200:
        reversePrice = 201.99

    return lowPrice, reversePrice

def load_cards_from_json(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list): return raw
    if isinstance(raw, dict):
        for k in ["data","cards","results","items"]:
            if k in raw and isinstance(raw[k], list): return raw[k]
    return []

def load_set_names(json_path=SET_MAPPING_JSON):
    mapping = {}
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    mapping[str(k).lower().strip()] = str(v).strip() if v is not None else ""
                print(f"Set-Namen geladen aus: {json_path} (Anzahl: {len(mapping)})")
        except Exception as e:
            print("Warnung: set_mapping.json konnte nicht gelesen werden:", e)
    else:
        print("Hinweis: data/set_mapping.json nicht gefunden – SetName bleibt leer.")
    return mapping

def load_set_years(csv_path=SET_YEARS_CSV):
    mapping = {}
    if os.path.exists(csv_path):
        try:
            sy = pd.read_csv(csv_path)
            cols = {c.lower(): c for c in sy.columns}
            code_col = cols.get("set") or cols.get("set_code") or cols.get("code")
            year_col = cols.get("jahr") or cols.get("year") or cols.get("release_year")
            if code_col and year_col:
                sy[code_col] = sy[code_col].astype(str).str.lower().str.strip()
                mapping = dict(zip(sy[code_col], sy[year_col]))
                print(f"Set-Jahre geladen aus: {csv_path} (Anzahl: {len(mapping)})")
            else:
                print("Warnung: set_years.csv ohne passende Spalten (erwartet: Set/Jahr).")
        except Exception as e:
            print("Warnung: set_years.csv konnte nicht gelesen werden:", e)
    else:
        print("Hinweis: data/set_years.csv nicht gefunden – Jahr fällt auf 0 zurück.")
    return mapping

def extract_card_name_features(name: str) -> dict:
    #print(f"{name} in extract")
    # Sonderbezeichnungen Listen (vorn/hinten)
    prefix_tags = ["mega"]
    suffix_tags = ["ex", "v", "vmax", "gx", "vstar", "break"]
    
    # Extrahierte Variablen
    features = {
        "trainer": None,
        "pokemon": [],
        "prefix": None,
        "suffix": None
    }
    
    # Vorverarbeitung: Strip, normalize whitespace
    name_clean = name.lower().strip()
    
    # Trainer extrahieren (mit 's oder s')
    m = re.match(r"(.+?'s|.+?s')\s+(.+)", name_clean)
    if m:
        features["trainer"] = m.group(1)
        name_clean = m.group(2)
    
    # Aufteilen bei " & " für mehrere Pokémon
    parts = name_clean.split(" & ")
    
    # Einzelne Teile untersuchen
    for part in parts:
        tokens = part.split()
        if not tokens:
            continue

        # Prefix-Tag prüfen (ganz vorn)
        if tokens[0] in prefix_tags:
            features["prefix"] = tokens[0]
            tokens = tokens[1:]

        # Suffix-Tag prüfen (ganz hinten)
        if tokens and tokens[-1] in suffix_tags:
            features["suffix"] = tokens[-1]
            tokens = tokens[:-1]
        
        # Was übrig bleibt: Pokémon-Namen (auch bei mehreren Teilen)
        name_pokemon = " ".join(tokens)
        if name_pokemon:
            features["pokemon"].append(name_pokemon)
    
    return features

def extract_features():
    set_to_name = load_set_names()
    set_to_year = load_set_years()

    # Quelle: NUR json/ (rekursiv). Snapshots kommen via sync_backend_cache.py hier rein.
    files = sorted(set(
        # glob.glob(os.path.join("json", "*.json")) +
        # glob.glob(os.path.join("json", "**", "*.json"), recursive=True)
        glob.glob("json/2025-09-27/*.json")
    ))
    if not files:
        raise SystemExit('Keine JSONs unter "json/". Bitte zuerst sync_backend_cache.py ausführen oder Dateien ablegen.')

    rows = []
    for path in files:
        print(path)
        cards = load_cards_from_json(path)
        snap_date = date_from_path(path)
        for c in cards:
            card_id = c.get("id")
            rarity  = c.get("rarity")
            name    = c.get("name")
            if name is None:
                continue
            print(name)
            name_features = extract_card_name_features(name)

            set_code = infer_set_from_id(card_id)
            if set_code == "unknown":
                try:
                    set_code = str(((c.get("set") or {}).get("id") or "")).lower()
                except Exception:
                    pass
                if not set_code:
                    set_code = "unknown"

            cm = c.get("cardmarket") or {}
            prices = cm.get("prices") or cm
            lowPrice, reversePrice = pick_price(prices)

            jahr = set_to_year.get(set_code, 0)
            try: jahr = int(jahr) if pd.notna(jahr) else 0
            except Exception: jahr = 0
            set_name = set_to_name.get(set_code, "")

            foiling = map_holo(rarity, prices)

            for foil in foiling:
                if "reverse" in foil:
                    price = reversePrice
                else:
                    price = lowPrice

                rows.append({
                    "Prefix": name_features["prefix"],
                    "Suffix": name_features["suffix"],
                    "Trainer": name_features["trainer"],
                    "Pokemon": name_features["pokemon"],
                    "Name": name,
                    "ID": card_id,
                    "SeltenheitCode": map_seltenheit_code(rarity),
                    "Jahr": jahr,
                    "Preis": price,
                    "Set": set_code,
                    "Sprache": "eu",
                    "Holo": foil,
                    "SetName": set_name,
                    "Datum": snap_date
                })

    df = pd.DataFrame(rows)

    for col in ["Set","Holo","Zustand","Sprache","Edition","Grading","SeltenheitCode"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    df = df[df["Preis"].notna() & (df["Preis"] > 0) & (df["Preis"] < 100000)].copy()

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "training_data.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Exportiert {len(df)} Zeilen -> {out_path}")

if __name__ == "__main__":
    extract_features()
