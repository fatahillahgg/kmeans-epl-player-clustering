"""Visualisasi: elbow + silhouette, heatmap profil klaster, scatter PCA 2D."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


def plot_elbow_silhouette(sweep, chosen_k, path):
    """Dua panel: inertia (elbow) dan silhouette score terhadap k."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(sweep["k"], sweep["inertia"], "o-", color=PALETTE[0])
    axes[0].set(title="Metode Elbow", xlabel="Jumlah klaster (k)", ylabel="Inertia (WCSS)")
    axes[1].plot(sweep["k"], sweep["silhouette"], "s-", color=PALETTE[1])
    axes[1].set(title="Silhouette Score", xlabel="Jumlah klaster (k)", ylabel="Silhouette")
    for ax in axes:
        ax.axvline(chosen_k, ls="--", color="gray", label=f"k terpilih = {chosen_k}")
        ax.set_xticks(list(sweep["k"]))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap(profile, cluster_names, path):
    """Heatmap rata-rata z-score fitur per klaster (baris = klaster)."""
    fig, ax = plt.subplots(figsize=(13, 0.9 * len(profile) + 3))
    vmax = np.abs(profile.values).max()
    im = ax.imshow(profile.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(profile.shape[1]))
    ax.set_xticklabels(profile.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(profile)))
    ax.set_yticklabels([f"{c}: {cluster_names[c]}" for c in profile.index])
    for i in range(profile.shape[0]):
        for j in range(profile.shape[1]):
            ax.text(j, i, f"{profile.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set(title="Profil klaster: rata-rata fitur per 90 menit (z-score)", xlabel="Fitur", ylabel="Klaster")
    fig.colorbar(im, ax=ax, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(X, labels, cluster_names, path, annotate=None, meta=None):
    """Scatter PCA 2D berwarna per klaster. annotate = daftar nama pemain yang diberi label."""
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=28, alpha=0.8, color=PALETTE[c % len(PALETTE)],
                   label=f"{c}: {cluster_names[c]} (n={m.sum()})")
    if annotate and meta is not None:
        names = meta["player_name"].to_numpy()
        for n in annotate:
            for i in np.flatnonzero(names == n):
                ax.annotate(n, Z[i], fontsize=8, xytext=(4, 4), textcoords="offset points")
    ev = pca.explained_variance_ratio_
    ax.set(title="Klaster gaya bermain pemain Premier League 2025/26 (proyeksi PCA)",
           xlabel=f"PC1 ({ev[0]:.1%} variansi)", ylabel=f"PC2 ({ev[1]:.1%} variansi)")
    ax.grid(alpha=0.3)
    ax.legend(title="Klaster")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return float(ev.sum())
