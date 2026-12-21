"""Evaluasi klastering: elbow, silhouette, tabel silang posisi, pemain hibrida, stabilitas (ARI)."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from sklearn.cluster import KMeans


def fit_kmeans(X, k, seed=42, n_init=10):
    """K-Means scikit-learn (k-means++, algoritma Lloyd) dengan seed tetap."""
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(X)


def sweep_k(X, ks=range(2, 11), seed=42, n_init=20):
    """Hitung inertia dan silhouette untuk tiap k (FR-4.1, FR-4.2)."""
    rows = []
    for k in ks:
        m = fit_kmeans(X, k, seed, n_init)
        rows.append({
            "k": k,
            "inertia": float(m.inertia_),
            "silhouette": float(silhouette_score(X, m.labels_)),
            "min_cluster_size": int(np.bincount(m.labels_).min()),
        })
    return pd.DataFrame(rows)


def crosstab_position(labels, positions):
    """Tabel silang klaster x posisi resmi (FR-5.3)."""
    return pd.crosstab(pd.Series(labels, name="klaster"), pd.Series(positions, name="posisi"))


def find_hybrids(labels, meta, max_share=0.15):
    """Pemain 'hibrida': posisi resminya jarang di klasternya (FR-5.4).

    Pemain masuk daftar jika porsi posisinya dalam klaster < max_share.
    Mengembalikan DataFrame (nama, klub, posisi, klaster, porsi posisi, posisi dominan).
    """
    df = meta.reset_index(drop=True).copy()
    df["klaster"] = labels
    share = df.groupby("klaster")["position"].value_counts(normalize=True)
    dominant = df.groupby("klaster")["position"].agg(lambda s: s.value_counts().idxmax())
    df["porsi_posisi"] = [share[(c, p)] for c, p in zip(df["klaster"], df["position"])]
    df["posisi_dominan"] = df["klaster"].map(dominant)
    out = df[df["porsi_posisi"] < max_share]
    cols = ["player_name", "team_name", "position", "klaster", "porsi_posisi", "posisi_dominan"]
    return out.sort_values("porsi_posisi")[cols].reset_index(drop=True)


def stability_ari(X, k, seeds=range(10), n_init=10):
    """Klastering ulang dengan seed berbeda lalu hitung ARI antar pasangan (FR-5.6).

    Mengembalikan (rata-rata ARI, minimum ARI, daftar label per seed).
    """
    all_labels = [fit_kmeans(X, k, s, n_init).labels_ for s in seeds]
    aris = [adjusted_rand_score(a, b) for a, b in combinations(all_labels, 2)]
    return float(np.mean(aris)), float(np.min(aris)), all_labels


def cluster_profile(X_raw, labels):
    """Rata-rata fitur (z-score) per klaster, untuk heatmap dan interpretasi (FR-5.1)."""
    Z = (X_raw - X_raw.mean()) / X_raw.std(ddof=0)
    return Z.groupby(np.asarray(labels)).mean()


def top_features(profile, n=5):
    """Fitur dengan z-score rata-rata tertinggi dan terendah untuk tiap klaster."""
    out = {}
    for c, row in profile.iterrows():
        s = row.sort_values(ascending=False)
        out[c] = {"tinggi": s.head(n).round(2).to_dict(), "rendah": s.tail(n).round(2).to_dict()}
    return out


def similar_players(X, meta, name, n=5):
    """Lima pemain paling mirip (jarak Euclidean pada fitur terstandardisasi) (FR-5.7)."""
    names = meta["player_name"].to_numpy()
    idx = np.flatnonzero(names == name)
    if len(idx) == 0:
        raise KeyError(f"Pemain tidak ditemukan: {name}")
    d = np.sqrt(((X - X[idx[0]]) ** 2).sum(axis=1))
    order = [i for i in d.argsort() if i != idx[0]][:n]
    res = meta.iloc[order][["player_name", "team_name", "position"]].copy()
    res["jarak"] = d[order]
    return res.reset_index(drop=True)


if __name__ == "__main__":
    from preprocessing import prepare

    data = prepare()
    X = data["X"]
    sweep = sweep_k(X)
    print(sweep.round(3).to_string(index=False))
    print("\nStabilitas ARI (10 seed):")
    for k in range(2, 11):
        mean, mn, _ = stability_ari(X, k)
        print(f"  k={k}: rata-rata {mean:.3f}, minimum {mn:.3f}")
