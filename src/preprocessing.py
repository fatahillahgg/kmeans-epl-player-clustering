"""Pra-pemrosesan data: baca, filter, per-90, buang fitur berkorelasi, standardisasi."""
import html
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / (
    "premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv"
)

MIN_MINUTES = 450
CORR_THRESHOLD = 0.9

# Kelompok fitur kandidat (PRD 4.2)
FEATURE_GROUPS = {
    "Serangan": ["goals", "totalShots", "shotsOnTarget", "bigChancesMissed", "successfulDribbles"],
    "Kreasi": ["assists", "keyPasses", "bigChancesCreated", "accurateCrosses", "accurateFinalThirdPasses"],
    "Distribusi": ["accuratePasses", "accuratePassesPercentage", "accurateLongBalls", "touches"],
    "Bertahan": ["tackles", "interceptions", "clearances", "blockedShots", "ballRecovery"],
    "Duel": ["aerialDuelsWon", "totalDuelsWon", "dispossessed", "wasFouled", "fouls"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
PERCENT_FEATURES = ["accuratePassesPercentage"]  # dipakai apa adanya


def load_data(path=DATA_PATH):
    """Baca CSV. Bukan UTF-8; dipakai cp1252, superset latin-1 yang juga benar membaca
    huruf seperti š dan ž (byte 0x80-0x9F). Huruf seperti č/ć sudah menjadi '?' di berkas."""
    df = pd.read_csv(path, encoding="cp1252")
    for col in ("player_name", "team_name"):
        df[col] = df[col].map(html.unescape)  # 'Brighton &amp; Hove Albion' -> '&'
    return df


def filter_players(df, min_minutes=MIN_MINUTES):
    """Buang kiper dan pemain dengan menit main kurang dari min_minutes."""
    out = df[(df["position"] != "G") & (df["minutesPlayed"] >= min_minutes)]
    return out.reset_index(drop=True)


def per_90(df, features=FEATURES):
    """Ubah fitur hitungan menjadi per 90 menit; fitur persentase tidak diubah."""
    out = df[features].astype(float).copy()
    for f in features:
        if f not in PERCENT_FEATURES:
            out[f] = df[f] / df["minutesPlayed"] * 90
    return out


def drop_correlated(X, threshold=CORR_THRESHOLD):
    """Buang satu dari tiap pasangan fitur dengan |korelasi| > threshold.

    Fitur yang muncul belakangan dalam urutan kolom yang dibuang.
    Mengembalikan (X tanpa fitur terbuang, daftar (dibuang, dipertahankan, r)).
    """
    corr = X.corr().abs()
    dropped, kept_by = [], []
    cols = list(X.columns)
    for i, a in enumerate(cols):
        if a in dropped:
            continue
        for b in cols[i + 1:]:
            if b not in dropped and corr.loc[a, b] > threshold:
                dropped.append(b)
                kept_by.append((b, a, float(corr.loc[a, b])))
    return X.drop(columns=dropped), kept_by


def standardize(X):
    """Z-score per kolom (std populasi, ddof=0). Mengembalikan (array, mean, std)."""
    values = X.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return (values - mean) / std, mean, std


def prepare(path=DATA_PATH, min_minutes=MIN_MINUTES, threshold=CORR_THRESHOLD):
    """Jalankan seluruh pra-pemrosesan.

    Mengembalikan dict berisi:
      meta     : DataFrame identitas (player_name, team_name, position, minutesPlayed)
      X_raw    : fitur per-90 setelah seleksi (belum distandardisasi)
      X        : array terstandardisasi (n_pemain, n_fitur)
      features : nama fitur akhir
      dropped  : daftar (fitur dibuang, pasangan dipertahankan, korelasi)
    """
    df = filter_players(load_data(path), min_minutes)
    X_raw = per_90(df)
    if X_raw.isna().any().any():
        raise ValueError("Fitur mengandung NaN setelah per-90")
    X_raw, dropped = drop_correlated(X_raw, threshold)
    X, _, _ = standardize(X_raw)
    meta = df[["player_name", "team_name", "position", "minutesPlayed"]].copy()
    return {"meta": meta, "X_raw": X_raw, "X": X, "features": list(X_raw.columns), "dropped": dropped}


if __name__ == "__main__":
    res = prepare()
    print("Pemain:", len(res["meta"]), res["meta"]["position"].value_counts().to_dict())
    print("Fitur akhir:", len(res["features"]), "dari", len(FEATURES))
    for d, k, r in res["dropped"]:
        print(f"  dibuang {d} (r={r:.2f} dengan {k})")
    print("mean~0:", np.allclose(res["X"].mean(axis=0), 0), "std~1:", np.allclose(res["X"].std(axis=0), 1))
