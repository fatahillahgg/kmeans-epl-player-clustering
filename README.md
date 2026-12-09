# Pengelompokan Gaya Bermain Pemain Premier League dengan K-Means

Tugas Besar Kecerdasan Buatan (pengenalan pola, teknik klastering). Pemain Premier League musim 2025/26 (sampai pekan ke-31) dikelompokkan berdasarkan statistik per 90 menit menggunakan K-Means yang diimplementasikan dari nol dengan NumPy, lalu setiap klaster ditafsirkan sebagai satu gaya bermain.

## Hasil singkat

353 pemain lapangan (menit main ≥ 450, tanpa kiper), 22 fitur, k = 4:

| Klaster | Label (interpretasi) | Jumlah |
|---|---|---|
| 0 | Kreator / winger | 81 |
| 1 | Pemutus serangan / bek sayap (serbaguna) | 147 |
| 2 | Bek tengah / penjaga lini | 74 |
| 3 | Penyerang murni | 51 |

- Inertia K-Means buatan sendiri berselisih kurang dari 0,3% dari scikit-learn untuk k = 2 sampai 8.
- Stabilitas antar 10 seed: ARI rata-rata 0,971 (minimum 0,940).
- Silhouette sekitar 0,17: klaster tidak terpisah tegas, gaya bermain lebih mirip spektrum.
- 11 pemain "hibrida" yang posisi resminya jarang di klasternya (`outputs/pemain_hibrida.csv`).

Detail dan analisis lengkap ada di [LAPORAN.md](LAPORAN.md).

## Struktur

```
├── data/                  # dataset CSV
├── src/
│   ├── preprocessing.py   # baca, filter, per-90, buang fitur berkorelasi, z-score
│   ├── kmeans.py          # K-Means dari nol (k-means++, n_init, validasi vs sklearn)
│   ├── evaluation.py      # elbow, silhouette, ARI, tabel silang, hibrida, pemain mirip
│   └── visualization.py   # grafik elbow/silhouette, heatmap, PCA
├── main.py                # alur lengkap
├── outputs/               # gambar dan tabel hasil
├── PRD.md                 # kebutuhan proyek
├── plan.md                # rencana kerja
└── LAPORAN.md             # laporan
```

## Cara menjalankan

Butuh Python 3.10+.

```bash
pip install -r requirements.txt
python main.py
```

Seed tetap 42 dan path data relatif, sehingga hasil dapat direproduksi. Seluruh proses berjalan beberapa menit (validasi, sweep k = 2..10, dan uji stabilitas). Hasil ditulis ke `outputs/`.

Fungsi yang bisa dipakai terpisah:

```python
from preprocessing import prepare
from kmeans import KMeansScratch
from evaluation import similar_players

data = prepare()
model = KMeansScratch(n_clusters=4, n_init=50, random_state=42).fit(data["X"])
print(similar_players(data["X"], data["meta"], "Declan Rice"))
```

(jalankan dari folder `src/` atau tambahkan `src` ke `sys.path`).

## Metode

1. Buang kiper dan pemain dengan menit main < 450.
2. Ubah statistik hitungan menjadi per 90 menit (persentase dipakai apa adanya).
3. Buang satu dari tiap pasangan fitur dengan korelasi > 0,9 (`shotsOnTarget`, `touches`).
4. Standardisasi z-score.
5. K-Means: inisialisasi k-means++, algoritma Lloyd, `n_init` restart, ambil inertia terendah.
6. Pilih k dari elbow, silhouette, stabilitas ARI, dan keterinterpretasian.
7. Interpretasi klaster dari profil fitur; label peran adalah tafsiran, bukan keluaran algoritma.

## Catatan

- Berkas data bukan UTF-8. Dibaca sebagai `cp1252` (superset latin-1 yang juga benar membaca huruf seperti š). Huruf seperti č dan ć sudah menjadi `?` di berkas asli.
- Penjelasan peran pemain hibrida berdasar statistik saja, belum diverifikasi dengan peran taktis sebenarnya.
- Dataset berasal dari statistik Premier League 2025/26; pastikan penggunaannya sesuai ketentuan sumber aslinya.

## Lisensi

Belum ditentukan. Dibuat untuk keperluan tugas kuliah.
