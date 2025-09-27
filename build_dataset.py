# build_dataset.py
import json, glob, os, re
import pandas as pd

SET_YEARS_CSV = "data/set_years.csv"
SET_MAPPING_JSON = "data/set_mapping.json"

def map_seltenheit_numeric(rarity: str) -> int:
    if not isinstance(rarity, str): return 1
    r = rarity.lower()
    if any(k in r for k in ["ultra","secret","gold","rainbow","full art","fullart","vmax","vstar","ex","gx"]): return 3
    if "holo" in r or "foil" in r: return 3
    if "rare" in r or "uncommon" in r: return 2
    return 1

def map_seltenheit_code(rarity: str) -> str:
    if not isinstance(rarity, str): return "r"
    r = rarity.lower().strip()
    if "special illustration" in r or "sir" in r: return "sir"
    if "illustration" in r or re.search(r"\bir\b", r): return "ir"
    if "hyper" in r or "rainbow" in r or "secret" in r or "gold" in r: return "hr"
    if "ultra" in r or any(tok in r for tok in [" ex", " gx", "vmax", "vstar", " v "]): return "ur"
    if "rare" in r: return "r"
    if "uncommon" in r: return "u"
    if "common" in r: return "c"
    if "holo" in r or "foil" in r: return "ur"
    if "promo" in r: return "p"
    return "r"

# TODO: Mapping auf prices statt rarity
def map_holo(rarity: str) -> str:
    if not isinstance(rarity, str): return "unknown"
    r = rarity.lower()
    if "reverse" in r: return "reverse"
    if "gold" in r: return "gold"
    if "rainbow" in r: return "rainbow"
    if "full art" in r or "fullart" in r: return "fullart"
    if "holo" in r or "foil" in r: return "holo"
    return "none"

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
    reversePrice = prices.get("reverseHoloLow")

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

def main():
    set_to_name = load_set_names()
    set_to_year = load_set_years()

    # Quelle: NUR json/ (rekursiv). Snapshots kommen via sync_backend_cache.py hier rein.
    files = sorted(set(
        glob.glob(os.path.join("json", "*.json")) +
        glob.glob(os.path.join("json", "**", "*.json"), recursive=True)
    ))
    if not files:
        raise SystemExit('Keine JSONs unter "json/". Bitte zuerst sync_backend_cache.py ausführen oder Dateien ablegen.')

    rows = []
    for path in files:
        cards = load_cards_from_json(path)
        snap_date = date_from_path(path)
        for c in cards:
            card_id = c.get("id")
            rarity  = c.get("rarity")
            name    = c.get("name")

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

            rows.append({
                "Name": name,
                "ID": card_id,
                "SeltenheitCode": map_seltenheit_code(rarity),
                "Jahr": jahr,
                "Preis": lowPrice,
                "Set": set_code,
                "Sprache": "eu",
                "Holo": "normal",
                "SetName": set_name,
                "Datum": snap_date
            })
            
            if reversePrice is not None:
                rows.append({
                    "Name": name,
                    "ID": card_id,
                    "SeltenheitCode": map_seltenheit_code(rarity),
                    "Jahr": jahr,
                    "Preis": reversePrice,
                    "Set": set_code,
                    "Sprache": "eu",
                    "Holo": "reverse",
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
    main()
