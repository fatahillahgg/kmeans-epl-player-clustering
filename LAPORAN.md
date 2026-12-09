# Pengelompokan Gaya Bermain Pemain Premier League 2025/26 dengan K-Means

Mata kuliah Kecerdasan Buatan, Tugas Besar (teknik klastering, pengenalan pola).

## 1. Latar Belakang

Posisi resmi pemain (D, M, F, G) hanya memberi gambaran kasar tentang peran di lapangan. Dua gelandang bisa bermain sangat berbeda. Proyek ini memakai K-Means untuk mengelompokkan pemain Premier League musim 2025/26 (sampai pekan ke-31) berdasarkan statistik per 90 menit, lalu menafsirkan tiap klaster sebagai satu gaya bermain.

Tujuan: (1) mengimplementasikan K-Means dari nol dengan NumPy dan membandingkannya dengan scikit-learn, (2) menentukan k secara objektif, (3) menafsirkan klaster menjadi label peran dan membandingkannya dengan posisi resmi, (4) menjelaskan hasil dan keterbatasannya.

## 2. Landasan Teori K-Means

K-Means membagi n titik menjadi k klaster dengan meminimalkan inertia (jumlah kuadrat jarak titik ke centroid klasternya):

J = sum_j sum_{x in C_j} ||x - mu_j||^2

Algoritma (Lloyd):
1. Inisialisasi k centroid. Dipakai k-means++: centroid pertama acak, centroid berikutnya dipilih dengan peluang proporsional pada kuadrat jarak ke centroid terdekat, sehingga centroid awal tersebar.
2. Assign: tiap titik masuk ke centroid terdekat (jarak Euclidean).
3. Update: tiap centroid diganti rata-rata anggotanya.
4. Ulangi langkah 2 dan 3 sampai centroid tidak berubah atau mencapai iterasi maksimum.

K-Means hanya menjamin optimum lokal, sehingga dijalankan beberapa kali (`n_init`) dan diambil inertia terendah. Karena berbasis jarak Euclidean, fitur harus distandardisasi.

Pemilihan k memakai dua metrik:
- Elbow: inertia terhadap k, dicari titik tekukan.
- Silhouette: s = (b - a) / max(a, b), dengan a rata-rata jarak ke anggota klaster sendiri dan b rata-rata jarak ke klaster terdekat lain. Nilai mendekati 1 berarti klaster terpisah jelas.

Stabilitas diukur dengan Adjusted Rand Index (ARI) antar hasil dengan seed berbeda. ARI 1 berarti pengelompokan identik.

## 3. Dataset dan Pra-pemrosesan

Dataset: `premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv`, 517 pemain, 20 klub, 99 kolom. Posisi: M 213, D 172, F 97, G 35.

Langkah (`src/preprocessing.py`):
1. Baca CSV dengan encoding cp1252 (berkas bukan UTF-8; byte 0x9A harus terbaca sebagai š). Entitas HTML pada nama klub ("&amp;") dibersihkan. Huruf seperti č, ć, dan đ sudah menjadi "?" di berkas asli.
2. Buang kiper (statistiknya berbeda total) dan pemain dengan menit main kurang dari 450. Tersisa 353 pemain: M 154, D 134, F 65.
3. Ubah fitur hitungan menjadi per 90 menit. `accuratePassesPercentage` dipakai apa adanya.
4. 24 fitur kandidat dari lima kelompok: serangan, kreasi, distribusi, bertahan, duel. `rating`, posisi, nama, dan klub tidak dipakai sebagai fitur. `expectedGoals`, `expectedAssists`, dan `goalsPrevented` tidak dipakai, sehingga tidak ada imputasi.
5. Buang satu dari tiap pasangan fitur dengan korelasi lebih dari 0,9: `shotsOnTarget` (r 0,91 dengan `totalShots`) dan `touches` (r 0,94 dengan `accuratePasses`). Tersisa 22 fitur.
6. Standardisasi z-score.

## 4. Hasil dan Analisis

### 4.1 Validasi implementasi

`KMeansScratch` (`src/kmeans.py`) dibandingkan dengan `sklearn.cluster.KMeans` (seed 42, `n_init=10`). Selisih relatif inertia di bawah 0,3% untuk k = 2 sampai 8 (maksimum 2,2e-3 di k = 8). Di k = 9 selisihnya 1,1% dan hasil sendiri justru lebih rendah (3620,8 dibanding 3660,5). ARI antar label kedua implementasi 0,99 (k = 2) turun sampai 0,55 (k = 10). Penurunan ini berasal dari perbedaan optimum lokal pada k besar, bukan dari kesalahan algoritma.

### 4.2 Pemilihan k

(seed 42, `n_init=20`; ARI dari 10 seed)

| k | Inertia | Silhouette | Klaster terkecil | ARI rata-rata | ARI min |
|---|---|---|---|---|---|
| 2 | 5913 | 0,236 | 139 | 0,995 | 0,989 |
| 3 | 5148 | 0,210 | 52 | 0,909 | 0,811 |
| 4 | 4563 | 0,174 | 51 | 0,971 | 0,940 |
| 5 | 4274 | 0,173 | 35 | 0,844 | 0,565 |
| 6 | 4040 | 0,154 | 41 | 0,859 | 0,762 |
| 7 | 3862 | 0,150 | 33 | 0,746 | 0,561 |
| 8 | 3740 | 0,151 | 3 | 0,756 | 0,474 |
| 9 | 3621 | 0,127 | 3 | 0,672 | 0,509 |
| 10 | 3536 | 0,114 | 3 | 0,640 | 0,455 |

Elbow tidak menunjukkan siku tajam dan silhouette turun landai. Dipilih k = 4 karena: stabilitas tertinggi setelah k = 2, semua klaster cukup besar (terkecil 51 pemain), dan klaster dapat ditafsirkan. k = 2 terlalu kasar, k = 5 memecah kelompok kreator tetapi tidak stabil, dan mulai k = 8 muncul klaster berisi 3 pemain (outlier). Gambar: `outputs/elbow_silhouette.png`.

### 4.3 Profil klaster (k = 4, `n_init=50`)

| Klaster | Label | n | Fitur menonjol |
|---|---|---|---|
| 0 | Kreator / winger | 81 | keyPasses, successfulDribbles, bigChancesCreated |
| 1 | Pemutus serangan / bek sayap | 147 | tackles, ballRecovery, interceptions |
| 2 | Bek tengah / penjaga lini | 74 | clearances, aerialDuelsWon, accurateLongBalls |
| 3 | Penyerang murni | 51 | goals, totalShots, bigChancesMissed |

Heatmap: `outputs/heatmap_profil.png`. Label adalah hasil interpretasi, bukan keluaran algoritma. Klaster 1 paling lemah profilnya: z-score hampir semua fitur dekat 0 dan hanya `tackles` yang menonjol (+0,7), sehingga lebih tepat dibaca sebagai gelandang atau bek sayap serbaguna.

### 4.4 Perbandingan dengan posisi resmi

| Klaster | D | F | M |
|---|---|---|---|
| 0 | 1 | 20 | 60 |
| 1 | 61 | 1 | 85 |
| 2 | 72 | 0 | 2 |
| 3 | 0 | 44 | 7 |

Klaster 2 dan 3 hampir sama dengan posisi D dan F. Klaster 0 dan 1 memecah posisi M menurut peran (menyerang atau bertahan) dan menyerap sebagian D (bek sayap) dan F (winger). Artinya gaya bermain tidak identik dengan posisi.

### 4.5 Pemain hibrida

Pemain yang porsi posisi resminya di bawah 15% di klasternya (11 pemain):

| Pemain | Klub | Posisi | Klaster |
|---|---|---|---|
| Amine Adli | Bournemouth | F | 1 (pemutus/serbaguna) |
| Keane Lewis-Potter | Brentford | D | 0 (kreator) |
| Amadou Onana | Aston Villa | M | 2 (bek tengah) |
| Tomáš Souček | West Ham United | M | 2 (bek tengah) |
| Kevin Schade | Brentford | M | 3 (penyerang) |
| Habib Diarra | Sunderland | M | 3 (penyerang) |
| Chemsdine Talbi | Sunderland | M | 3 (penyerang) |
| Antoine Semenyo | Manchester City | M | 3 (penyerang) |
| Simon Adingra | Sunderland | M | 3 (penyerang) |
| Justin Devenny | Crystal Palace | M | 3 (penyerang) |
| Marshall Munetsi | Wolverhampton | M | 3 (penyerang) |

Pola umum: gelandang yang bermain di depan (profil menyerang) masuk klaster penyerang, gelandang bertahan jangkung masuk klaster bek tengah, dan bek sayap yang menyerang masuk klaster kreator. Penjelasan per pemain di atas didasarkan pada statistik, belum diverifikasi dengan peran taktis sebenarnya. File lengkap: `outputs/pemain_hibrida.csv`.

### 4.6 Visualisasi PCA

`outputs/pca_klaster.png`. Dua komponen utama hanya menjelaskan 50,9% variansi (PC1 31,3%, PC2 19,5%). Klaster 2 (bek) dan 3 (penyerang) terpisah cukup jelas, sedangkan klaster 0 dan 1 bersinggungan dengan klaster lain. Sebaran bersifat kontinu, mendukung pembacaan bahwa gaya bermain adalah spektrum.

### 4.7 Stabilitas

ARI antar 10 seed pada k = 4: rata-rata 0,971, minimum 0,940, sehingga hasil stabil terhadap inisialisasi.

## 5. Keterbatasan

- Silhouette hanya sekitar 0,17: klaster tidak terpisah tegas. Hasil lebih tepat dibaca sebagai kecenderungan gaya bermain.
- Statistik berbasis hitungan dan tidak memuat posisi di lapangan atau konteks taktik. Peran yang dibaca dari klaster adalah dugaan.
- Hanya 31 pekan dan minimal 450 menit, sehingga pemain dengan menit sedikit tidak tercakup.
- Pilihan k = 4 bersifat subjektif sebagian, karena elbow tidak jelas.
- Kiper tidak diklasterkan.
- Sebagian huruf nama pemain hilang di data asli.
- PCA 2D hanya menangkap separuh variansi.

## 6. Kesimpulan

K-Means buatan sendiri menghasilkan inertia yang hampir sama dengan scikit-learn. Dengan k = 4, 353 pemain terkelompok menjadi kreator/winger, pemutus serangan/serbaguna, bek tengah, dan penyerang murni, dengan stabilitas tinggi (ARI 0,971). Klaster sebagian besar sejalan dengan posisi resmi, tetapi memecah gelandang menurut peran dan menemukan 11 pemain hibrida. Gaya bermain bersifat spektrum, bukan kategori tegas.

## 7. Kontribusi Anggota

(Belum diisi: nama anggota dan pembagian tugas perlu diisi oleh kelompok.)

## 8. Reproduksi

```
pip install -r requirements.txt
python main.py
```

Seed tetap 42; hasil ditulis ke `outputs/`.
