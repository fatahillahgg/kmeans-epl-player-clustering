"""Pra-pemrosesan: baca, filter, per-90, standardisasi (6 variabel)."""
import html
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / (
    "premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv"
)

MIN_MINUTES = 450

# 6 variabel, masing-masing mewakili satu aspek permainan
FEATURES = [
    "goals",             # serangan
    "keyPasses",         # kreasi
    "accuratePasses",    # distribusi
    "tackles",           # bertahan (merebut bola)
    "clearances",        # bertahan (membuang bola)
    "aerialDuelsWon",    # duel udara
]


def load_data(path=DATA_PATH):
    """Baca CSV (cp1252, bukan UTF-8)."""
    df = pd.read_csv(path, encoding="cp1252")
    for col in ("player_name", "team_name"):
        df[col] = df[col].map(html.unescape)
    return df


def filter_players(df, min_minutes=MIN_MINUTES):
    """Buang kiper dan pemain dengan menit main < min_minutes."""
    return df[(df["position"] != "G") & (df["minutesPlayed"] >= min_minutes)].reset_index(drop=True)


def per_90(df, features=FEATURES):
    """Ubah hitungan menjadi per 90 menit."""
    out = df[features].astype(float).copy()
    for f in features:
        out[f] = df[f] / df["minutesPlayed"] * 90
    return out


def standardize(X):
    """Z-score per kolom (std populasi). Mengembalikan (array, mean, std)."""
    v = X.to_numpy(dtype=float)
    mean, std = v.mean(axis=0), v.std(axis=0)
    std[std == 0] = 1.0
    return (v - mean) / std, mean, std


def prepare(path=DATA_PATH, min_minutes=MIN_MINUTES):
    df = filter_players(load_data(path), min_minutes)
    X_raw = per_90(df)
    if X_raw.isna().any().any():
        raise ValueError("Fitur mengandung NaN setelah per-90")
    X, _, _ = standardize(X_raw)
    meta = df[["player_name", "team_name", "position", "minutesPlayed"]].copy()
    return {"meta": meta, "X_raw": X_raw, "X": X, "features": list(X_raw.columns)}


if __name__ == "__main__":
    res = prepare()
    print("Pemain:", len(res["meta"]), res["meta"]["position"].value_counts().to_dict())
    print("Variabel:", len(res["features"]), res["features"])
