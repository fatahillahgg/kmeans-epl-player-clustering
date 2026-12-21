"""Alur lengkap: python main.py  (csv ke outputs/csv, grafik ke outputs/grafik)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from evaluation import (cluster_profile, crosstab_position, find_hybrids,  # noqa: E402
                        fit_kmeans, stability_ari, sweep_k)
from preprocessing import prepare  # noqa: E402
from visualization import plot_elbow_silhouette, plot_heatmap, plot_pca  # noqa: E402

SEED = 42
K = 3  # tiga klaster: bertahan, lini tengah, penyerang
OUT = ROOT / "outputs"
CSV = OUT / "csv"      # tabel hasil
IMG = OUT / "grafik"   # gambar grafik
ROLE_ORDER = ["Bek / penjaga lini", "Gelandang / serbaguna", "Penyerang"]


def name_clusters(profile):
    """Label peran dari fitur pembeda (interpretasi, bukan keluaran algoritma)."""
    names, free = {}, set(profile.index)
    for label, feat in [("Penyerang", "goals"), ("Bek / penjaga lini", "clearances")]:
        c = max(free, key=lambda c: profile.loc[c, feat])
        names[c] = label
        free.remove(c)
    for c in free:
        names[c] = "Gelandang / serbaguna"
    return names


def main():
    CSV.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    data = prepare()
    X, meta = data["X"], data["meta"]
    print(f"Pemain: {len(meta)}, variabel: {len(data['features'])} -> {data['features']}")

    print("\n[1] Penentuan k")
    sweep = sweep_k(X, seed=SEED)
    sweep.to_csv(CSV / "sweep_k.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    plot_elbow_silhouette(sweep, K, IMG / "elbow_silhouette.png")

    print(f"\n[2] Klastering final k={K}")
    model = fit_kmeans(X, K, SEED, n_init=50)
    labels = model.labels_
    names = name_clusters(cluster_profile(data["X_raw"], labels))
    remap = {c: ROLE_ORDER.index(names[c]) for c in names}
    labels = np.array([remap[c] for c in labels])
    profile = cluster_profile(data["X_raw"], labels)
    names = name_clusters(profile)
    print(profile.round(2).to_string())
    plot_heatmap(profile, names, IMG / "heatmap_profil.png")
    profile.round(2).to_csv(CSV / "profil_klaster.csv")

    ct = crosstab_position(labels, meta["position"])
    ct.to_csv(CSV / "tabel_silang_posisi.csv")
    print("\nTabel silang klaster x posisi:\n", ct.to_string())
    print(f"Kesesuaian dengan posisi resmi: {ct.max(axis=1).sum() / len(meta):.1%}")

    hyb = find_hybrids(labels, meta)
    hyb["peran_klaster"] = hyb["klaster"].map(names)
    hyb.to_csv(CSV / "pemain_hibrida.csv", index=False, encoding="utf-8-sig")
    print(f"\nPemain hibrida (porsi posisi < 15% di klaster): {len(hyb)}")

    out = meta.copy()
    out["klaster"] = labels
    out["peran"] = out["klaster"].map(names)
    out.to_csv(CSV / "klaster_pemain.csv", index=False, encoding="utf-8-sig")

    var = plot_pca(X, labels, names, IMG / "pca_klaster.png",
                   annotate=list(hyb["player_name"].head(6)), meta=meta)
    print(f"\nPCA 2 komponen menjelaskan {var:.1%} variansi")

    print("\n[3] Stabilitas (ARI antar 10 seed)")
    mean, mn, _ = stability_ari(X, K)
    print(f"  rata-rata {mean:.3f}, minimum {mn:.3f}")


if __name__ == "__main__":
    main()
