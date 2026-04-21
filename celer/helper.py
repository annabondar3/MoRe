# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np

# === CONFIG: set your paths here ===
SENT_FIX_PATH = "sent_fix.tsv"
METADATA_PATH = "metadata.tsv"
OUT_PATH = "sent_fix.tsv"

def pick_col(df: pd.DataFrame, candidates):
    """Pick the first matching column from `candidates`, case-insensitive."""
    cols_cf = {c.casefold(): c for c in df.columns}
    for cand in candidates:
        key = cand.casefold()
        if key in cols_cf:
            return cols_cf[key]
    raise KeyError(f"Missing required column. Tried: {candidates}. Available: {list(df.columns)}")

def to_float_keep_nan(x):
    s = "" if pd.isna(x) else str(x).strip()
    if s in {".", "", "nan", "none", "NA", "NaN"}:
        return np.nan
    # allow comma decimals
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan

def is_english_l1(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip().casefold()
    return s in {"english", "en", "eng"} or "english" in s

# --- load ---
sent = pd.read_csv(SENT_FIX_PATH, sep="\t", dtype=str, keep_default_na=True)
meta = pd.read_csv(METADATA_PATH, sep="\t", dtype=str, keep_default_na=True)

# --- columns ---
sent_list_col = pick_col(sent, ["list", "List"])
meta_list_col = pick_col(meta, ["list", "List"])
meta_l1_col = pick_col(meta, ["L1", "l1"])
meta_mich_col = pick_col(meta, ["MichiganLG", "michiganlg", "MichiganLg", "michiganLG"])

# --- normalise join key ---
sent[sent_list_col] = sent[sent_list_col].astype(str).str.strip()
meta[meta_list_col] = meta[meta_list_col].astype(str).str.strip()

# --- reduce + deduplicate metadata by list ---
meta_small = meta[[meta_list_col, meta_l1_col, meta_mich_col]].copy()
meta_small = meta_small.drop_duplicates(subset=[meta_list_col], keep="first").copy()
meta_small = meta_small.rename(
    columns={meta_list_col: sent_list_col, meta_l1_col: "_meta_L1", meta_mich_col: "_MichiganLG"}
)

# --- merge ---
df = sent.merge(meta_small, on=sent_list_col, how="left")

# --- compute L1 (binary) ---
df["L1"] = df["_meta_L1"].apply(lambda x: 1 if is_english_l1(x) else 0).astype("Int64")

# --- compute L2 level ---
# 0 if native tongue is English
# 1 if not English and MichiganLG >= 40
# 2 if not English and MichiganLG < 40
mich = df["_MichiganLG"].apply(to_float_keep_nan)

df["L2_level"] = pd.Series(np.nan, index=df.index, dtype="Float64")
df.loc[df["L1"] == 1, "L2_level"] = 0
df.loc[(df["L1"] == 0) & (mich >= 40), "L2_level"] = 1
df.loc[(df["L1"] == 0) & (mich < 40),  "L2_level"] = 2

# if you prefer an integer column and you are sure there are no missing MichiganLG values:
# df["L2 level"] = df["L2 level"].astype("Int64")

# --- cleanup + save ---
df = df.drop(columns=["_meta_L1", "_MichiganLG"])
df.to_csv(OUT_PATH, sep="\t", index=False)

print(f"Saved: {OUT_PATH}")
print("Counts:")
print(df["L1"].value_counts(dropna=False))
print(df["L2 level"].value_counts(dropna=False))
