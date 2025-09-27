# data/sample_preview.py
import os
import pandas as pd

# 1) CSV finden
root = os.path.dirname(os.path.abspath(__file__))  # -> ...\poke_price_ai\data
proj = os.path.dirname(root)                        # -> ...\poke_price_ai
candidates = [os.path.join(proj, "data", "training_data.csv"),
              os.path.join(proj, "data.csv"),
              os.path.join(proj, "data", "data.csv")]
csv_path = next((p for p in candidates if os.path.exists(p)), None)
if not csv_path:
    raise FileNotFoundError("Keine CSV gefunden. Erwartet: data/training_data.csv oder data.csv")

df = pd.read_csv(csv_path)

# 2) Wunschspalten (nur die nehmen, die existieren)
wish = ["Set","SetName","Jahr","Sprache","Zustand","Holo","Edition","Grading","Seltenheit","Preis","Name"]
cols = [c for c in wish if c in df.columns]

parts = [
    df.loc[:, cols].head(3),
    df.loc[:, cols].tail(3),
]
n = min(len(df), 6)
if n > 0:
    parts.append(df.loc[:, cols].sample(n, random_state=42))
if "Jahr" in df.columns:
    parts.append(df[df["Jahr"] == 0].loc[:, cols].head(3))
if "Preis" in df.columns:
    parts.append(df.nlargest(min(len(df), 3), "Preis").loc[:, cols])

out = pd.concat(parts, ignore_index=True).drop_duplicates()

# 3) Immer in data/ schreiben + absoluten Pfad ausgeben
out_dir = root                                  # = ...\poke_price_ai\data
out_path = os.path.join(out_dir, "sample_for_review.csv")
out.to_csv(out_path, index=False, encoding="utf-8")

print(f"Fertig -> {out_path} (Zeilen: {len(out)}), Quelle: {csv_path}")

# 4) Zusätzlich die ersten 20 Zeilen in der Konsole zeigen (falls Editor verwirrt)
print("\n--- Vorschau (erste 20 Zeilen) ---")
with open(out_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        print(line.rstrip("\n"))
        if i >= 19:
            break
