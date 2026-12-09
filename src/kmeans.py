"""K-Means dari nol dengan NumPy (inisialisasi k-means++, algoritma Lloyd, n_init restart)."""
import numpy as np


def _sq_dists(X, C):
    """Jarak Euclidean kuadrat antara tiap titik X (n,d) dan tiap centroid C (k,d) -> (n,k)."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def kmeans_plusplus_init(X, k, rng):
    """Pilih k centroid awal: titik berikutnya dipilih dengan peluang proporsional D(x)^2."""
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = d2.sum()
        if total == 0:  # semua titik identik dengan centroid terpilih
            idx = rng.integers(n)
        else:
            idx = rng.choice(n, p=d2 / total)
        centers.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))
    return np.array(centers)


class KMeansScratch:
    """K-Means buatan sendiri.

    Parameter
    ---------
    n_clusters   : jumlah klaster k
    n_init       : jumlah restart; hasil dengan inertia terendah dipakai
    max_iter     : batas iterasi per restart
    tol          : berhenti jika pergeseran centroid (norma Frobenius) <= tol
    random_state : seed agar reproduksibel
    """

    def __init__(self, n_clusters=3, n_init=10, max_iter=300, tol=1e-8, random_state=42):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _run_once(self, X, rng):
        C = kmeans_plusplus_init(X, self.n_clusters, rng)
        for it in range(1, self.max_iter + 1):
            # Tahap assign: tiap titik ke centroid terdekat
            d2 = _sq_dists(X, C)
            labels = d2.argmin(axis=1)
            # Tahap update: centroid = rata-rata anggota
            new_C = C.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members) > 0:
                    new_C[j] = members.mean(axis=0)
                else:
                    # Klaster kosong: pindahkan centroid ke titik terjauh dari centroidnya
                    far = d2[np.arange(len(X)), labels].argmax()
                    new_C[j] = X[far]
                    d2[far, labels[far]] = 0.0
            shift = np.sqrt(((new_C - C) ** 2).sum())
            C = new_C
            if shift <= self.tol:  # centroid tidak berubah -> konvergen
                break
        d2 = _sq_dists(X, C)
        labels = d2.argmin(axis=1)
        inertia = float(d2[np.arange(len(X)), labels].sum())
        return C, labels, inertia, it

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters lebih besar dari jumlah sampel")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            res = self._run_once(X, rng)
            if best is None or res[2] < best[2]:
                best = res
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        return _sq_dists(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_


def validate_against_sklearn(X, ks=(3, 4, 5, 6), seed=42, n_init=10):
    """Bandingkan inertia dan label dengan sklearn.cluster.KMeans (FR-3.3).

    Mengembalikan list dict: k, inertia_scratch, inertia_sklearn, selisih relatif, ARI.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for k in ks:
        mine = KMeansScratch(k, n_init=n_init, random_state=seed).fit(X)
        ref = KMeans(k, init="k-means++", n_init=n_init, random_state=seed).fit(X)
        rows.append({
            "k": k,
            "inertia_scratch": mine.inertia_,
            "inertia_sklearn": float(ref.inertia_),
            "rel_diff": abs(mine.inertia_ - ref.inertia_) / ref.inertia_,
            "ARI": adjusted_rand_score(mine.labels_, ref.labels_),
        })
    return rows


if __name__ == "__main__":
    from preprocessing import prepare

    X = prepare()["X"]
    print(f"{'k':>2} {'scratch':>10} {'sklearn':>10} {'rel_diff':>9} {'ARI':>6}")
    for r in validate_against_sklearn(X, ks=range(2, 11)):
        print(f"{r['k']:>2} {r['inertia_scratch']:>10.2f} {r['inertia_sklearn']:>10.2f} "
              f"{r['rel_diff']:>9.2e} {r['ARI']:>6.3f}")
