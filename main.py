"""Alur lengkap: python main.py  (hasil ke outputs/)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from evaluation import (cluster_profile, crosstab_position, find_hybrids,  # noqa: E402
                        similar_players, stability_ari, sweep_k, top_features)
from kmeans import KMeansScratch, validate_against_sklearn  # noqa: E402
from preprocessing import prepare  # noqa: E402
from visualization import plot_elbow_silhouette, plot_heatmap, plot_pca  # noqa: E402

SEED = 42
K = 4  # dipilih dari elbow, silhouette, stabilitas ARI, dan keterinterpretasian (lihat laporan)
OUT = ROOT / "outputs"


def name_clusters(profile):
    """Beri label peran ke klaster berdasarkan fitur pembeda (interpretasi, bukan keluaran algoritma).

    Urutan: penyerang (goals), bek tengah (clearances), kreator (keyPasses), sisanya pemutus serangan.
    """
    rules = [("Penyerang murni", "goals"), ("Bek tengah / penjaga lini", "clearances"),
             ("Kreator / winger", "keyPasses")]
    names, free = {}, set(profile.index)
    for label, feat in rules:
        c = max(free, key=lambda c: profile.loc[c, feat])
        names[c] = label
        free.remove(c)
    for c in free:
        names[c] = "Pemutus serangan / bek sayap"
    return names


def main():
    OUT.mkdir(exist_ok=True)
    data = prepare()
    X, meta = data["X"], data["meta"]
    print(f"Pemain: {len(meta)}, fitur: {len(data['features'])}")

    print("\n[1] Validasi vs scikit-learn")
    val = validate_against_sklearn(X, ks=range(2, 11), seed=SEED)
    import pandas as pd
    pd.DataFrame(val).to_csv(OUT / "validasi_sklearn.csv", index=False)
    print(pd.DataFrame(val).round(4).to_string(index=False))

    print("\n[2] Penentuan k")
    sweep = sweep_k(X, seed=SEED)
    sweep.to_csv(OUT / "sweep_k.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    plot_elbow_silhouette(sweep, K, OUT / "elbow_silhouette.png")

    print(f"\n[3] Klastering final k={K}")
    model = KMeansScratch(K, n_init=50, random_state=SEED).fit(X)
    labels = model.labels_
    profile = cluster_profile(data["X_raw"], labels)
    names = name_clusters(profile)
    for c, v in top_features(profile, 4).items():
        print(f"  {c} [{names[c]}] n={int((labels == c).sum())} tinggi={list(v['tinggi'])} rendah={list(v['rendah'])}")
    plot_heatmap(profile, names, OUT / "heatmap_profil.png")
    profile.round(2).to_csv(OUT / "profil_klaster.csv")

    ct = crosstab_position(labels, meta["position"])
    ct.to_csv(OUT / "tabel_silang_posisi.csv")
    print("\nTabel silang klaster x posisi:\n", ct.to_string())

    hyb = find_hybrids(labels, meta)
    hyb["peran_klaster"] = hyb["klaster"].map(names)
    hyb.to_csv(OUT / "pemain_hibrida.csv", index=False, encoding="utf-8-sig")
    print(f"\nPemain hibrida (porsi posisi < 15% di klaster): {len(hyb)}")
    print(hyb.head(10).to_string(index=False))

    out = meta.copy()
    out["klaster"] = labels
    out["peran"] = out["klaster"].map(names)
    out.to_csv(OUT / "klaster_pemain.csv", index=False, encoding="utf-8-sig")

    var = plot_pca(X, labels, names, OUT / "pca_klaster.png",
                   annotate=list(hyb["player_name"].head(6)), meta=meta)
    print(f"\nPCA 2 komponen menjelaskan {var:.1%} variansi")

    print("\n[4] Stabilitas (ARI antar 10 seed)")
    mean, mn, _ = stability_ari(X, K)
    print(f"  rata-rata {mean:.3f}, minimum {mn:.3f}")

    ref = meta["player_name"].iloc[0]
    print(f"\n[5] Contoh pemain mirip dengan {ref}:\n", similar_players(X, meta, ref).to_string(index=False))


if __name__ == "__main__":
    main()
