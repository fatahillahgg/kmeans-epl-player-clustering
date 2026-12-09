# PRD: Pengelompokan Gaya Bermain Pemain Premier League dengan K-Means Clustering

**Mata kuliah:** Kecerdasan Buatan (Tugas Besar, Semester Ganjil 2025/2026)
**Opsi tugas:** Pengenalan Pola berbasis Pembelajaran Mesin, teknik Klastering (K-Means)
**Bahasa:** Python
**Deadline pengumpulan:** Sabtu, 3 Januari 2026 (program, laporan, video presentasi)

---

## 1. Latar Belakang

Posisi resmi pemain sepak bola (D, M, F, G) hanya memberi gambaran kasar tentang peran sebenarnya di lapangan. Dua gelandang bisa bermain sangat berbeda: satu fokus bertahan dan merebut bola, satu lagi fokus membangun serangan. Statistik performa yang rinci memungkinkan pola peran ini ditemukan secara otomatis tanpa label, dengan klastering.

Proyek ini memakai K-Means untuk mengelompokkan pemain Premier League musim 2025/26 (sampai pekan ke-31) berdasarkan statistik per 90 menit, lalu menafsirkan tiap klaster sebagai satu "gaya bermain".

## 2. Tujuan

1. Mengimplementasikan K-Means (dari nol dengan NumPy, lalu dibandingkan dengan scikit-learn) untuk mengelompokkan pemain berdasarkan gaya bermain.
2. Menentukan jumlah klaster optimal secara objektif (elbow dan silhouette).
3. Menafsirkan tiap klaster menjadi label peran yang bermakna dan membandingkannya dengan posisi resmi.
4. Menjelaskan teknik, hasil, dan keterbatasannya dalam laporan dan presentasi.

**Bukan tujuan:** memprediksi performa atau hasil pertandingan, menilai kualitas pemain, serta membuat aplikasi web atau antarmuka produksi.

## 3. Dataset

| Item | Nilai |
|---|---|
| File | `premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv` |
| Jumlah baris | 517 pemain, 20 klub |
| Jumlah kolom | 99 (statistik numerik, ditambah `player_name`, `team_name`, `position`) |
| Distribusi posisi | M = 213, D = 172, F = 97, G = 35 |
| Encoding | **latin-1** (bukan UTF-8; nama berakson akan rusak kalau salah baca) |
| Missing | `expectedGoals` (86 kosong), `expectedAssists` (4), `goalsPrevented` (483, hampir kosong) |

Syarat Tubes "minimal 100 sampel" terpenuhi. Setelah filter menit main (lihat 4.1), sampel yang tersisa kira-kira 379 pemain sebelum kiper dikeluarkan.

## 4. Ruang Lingkup dan Kebutuhan Fungsional

### 4.1 Pra-pemrosesan data (FR-1)

- FR-1.1: Baca CSV dengan `encoding='latin-1'`.
- FR-1.2: Buang kiper (`position == 'G'`). Statistik kiper berbeda total dan akan membentuk klaster sendiri secara trivial. Kiper dapat dibahas sebagai catatan saja.
- FR-1.3: Filter pemain dengan `minutesPlayed >= 450` agar statistik per 90 menit tidak bias oleh sampel kecil.
- FR-1.4: Hitung fitur per 90 menit: `nilai / minutesPlayed * 90`. Fitur persentase (misalnya akurasi passing) dipakai apa adanya.
- FR-1.5: Buang kolom yang hampir kosong (`goalsPrevented`). Untuk `expectedGoals` dan `expectedAssists`, gunakan `shotsOnTarget` dan `keyPasses` sebagai pengganti, atau isi dengan median posisi.
- FR-1.6: Standardisasi semua fitur (z-score), karena K-Means berbasis jarak Euclidean dan peka terhadap skala.
- FR-1.7: Tangani multikolinearitas dengan membuang satu dari tiap pasang fitur berkorelasi lebih dari 0,9, atau memakai PCA sebagai langkah opsional.

### 4.2 Pemilihan fitur (FR-2)

Kelompok fitur kandidat, semuanya per 90 menit kecuali persentase:

| Kelompok | Kolom |
|---|---|
| Serangan | `goals`, `totalShots`, `shotsOnTarget`, `bigChancesMissed`, `successfulDribbles` |
| Kreasi | `assists`, `keyPasses`, `bigChancesCreated`, `accurateCrosses`, `accurateFinalThirdPasses` |
| Distribusi | `accuratePasses`, `accuratePassesPercentage`, `accurateLongBalls`, `touches` |
| Bertahan | `tackles`, `interceptions`, `clearances`, `blockedShots`, `ballRecovery` |
| Duel | `aerialDuelsWon`, `totalDuelsWon`, `dispossessed`, `wasFouled`, `fouls` |

Kolom `rating`, `position`, dan identitas (nama, klub) **tidak** dipakai sebagai fitur klastering. `position` dipakai hanya untuk evaluasi dan interpretasi.

### 4.3 Implementasi K-Means (FR-3)

- FR-3.1: Implementasi dari nol dengan NumPy: inisialisasi centroid, tahap assign, tahap update, dan kriteria berhenti (centroid tidak berubah atau iterasi maksimum).
- FR-3.2: Inisialisasi k-means++ dan beberapa kali restart (n_init), lalu ambil hasil dengan inertia terendah.
- FR-3.3: Validasi implementasi sendiri terhadap `sklearn.cluster.KMeans` (inertia dan label sebanding).
- FR-3.4: Gunakan `random_state` tetap agar hasil dapat direproduksi.

### 4.4 Penentuan jumlah klaster (FR-4)

- FR-4.1: Uji k = 2 sampai 10.
- FR-4.2: Hitung dan plot inertia (elbow) serta silhouette score untuk tiap k.
- FR-4.3: Pilih k berdasarkan kombinasi kedua metrik dan keterinterpretasian klaster. Alasan pemilihan wajib dijelaskan di laporan.

### 4.5 Interpretasi dan evaluasi (FR-5)

- FR-5.1: Profil klaster: rata-rata tiap fitur per klaster dalam bentuk heatmap, dan fitur teratas yang membedakan klaster.
- FR-5.2: Beri label peran pada tiap klaster, misalnya bek penjaga lini, gelandang pengatur serangan, gelandang pemutus serangan, winger kreatif, dan penyerang murni. Label ini hasil interpretasi, bukan keluaran algoritma.
- FR-5.3: Tabel silang klaster terhadap posisi resmi (D/M/F), untuk melihat kecocokannya.
- FR-5.4: Daftar pemain "hibrida", yaitu pemain yang masuk klaster tidak lazim untuk posisi resminya, beserta contoh dan penjelasannya.
- FR-5.5: Visualisasi 2D dengan PCA, diberi warna per klaster.
- FR-5.6: Uji stabilitas: ulangi dengan seed berbeda dan hitung kesamaan label (Adjusted Rand Index).
- FR-5.7 (opsional): fungsi untuk mencari 5 pemain paling mirip dengan pemain tertentu berdasarkan jarak ke centroid atau antarpemain.

## 5. Kebutuhan Non-Fungsional

- Kode berstruktur dan bersih: fungsi terpisah per tahap, komentar secukupnya, `requirements.txt`.
- Hasil reproduksibel: seed tetap, path data relatif.
- Visualisasi jelas: sumbu berlabel, judul, legenda.
- Dapat dijalankan ulang dari awal sampai akhir dengan satu perintah atau satu notebook.
- Stack: Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scikit-learn` (hanya untuk pembanding, PCA, dan metrik).

## 6. Deliverable

| No | Deliverable | Isi |
|---|---|---|
| 1 | Program Python | `kmeans.py` (implementasi), `main.py` atau notebook (alur lengkap), `requirements.txt` |
| 2 | Dokumen laporan | Latar belakang, landasan teori K-Means, dataset dan pra-pemrosesan, hasil dan analisis, kesimpulan, kontribusi tiap anggota |
| 3 | Video presentasi kelompok | Penjelasan masalah, teknik, demo kode, hasil, dan kesimpulan |

Penilaian mencakup program, dokumen, penguasaan teknik oleh tiap anggota, dan presentasi. Setiap anggota harus bisa menjelaskan jalannya algoritma, bukan hanya menjalankan kode.

## 7. Struktur Repositori

```
proyek-kmeans-epl/
├── data/
│   └── premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv
├── src/
│   ├── preprocessing.py     # baca, filter, per-90, standardisasi
│   ├── kmeans.py            # K-Means dari nol
│   ├── evaluation.py        # elbow, silhouette, ARI, tabel silang
│   └── visualization.py     # heatmap, PCA scatter, elbow plot
├── main.py
├── requirements.txt
├── outputs/                 # gambar dan tabel hasil
└── PRD.md
```

## 8. Kriteria Keberhasilan

- K-Means buatan sendiri menghasilkan inertia dalam selisih kecil dari scikit-learn pada data dan seed yang sama.
- Nilai k dipilih dengan alasan kuantitatif (elbow dan silhouette) dan kualitatif.
- Setiap klaster dapat diberi label peran yang masuk akal dan didukung data.
- Hasil stabil pada beberapa seed (ARI tinggi).
- Laporan dan video menjelaskan teknik, bukan hanya hasil akhir.

## 9. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Encoding salah, nama pemain rusak | Tabel hasil sulit dibaca | Gunakan `latin-1` sejak awal |
| Pemain dengan menit sedikit | Statistik per 90 ekstrem | Filter minimal 450 menit |
| Fitur berskala berbeda | Klaster didominasi satu fitur | Standardisasi z-score |
| Fitur terlalu banyak dan saling berkorelasi | Klaster kabur | Seleksi fitur, buang korelasi tinggi, PCA opsional |
| Silhouette rendah (data tidak terpisah tegas) | Klaster sulit dipertahankan | Jelaskan bahwa gaya bermain berupa spektrum, tampilkan pemain hibrida sebagai temuan |
| K-Means peka inisialisasi | Hasil tidak stabil | k-means++, n_init banyak, uji ARI |
| Topik sama dengan kelompok lain | Pelanggaran aturan Tubes | Cek dan daftarkan topik di sheet kelompok |

## 10. Jadwal (menuju 3 Januari 2026)

| Periode | Kegiatan |
|---|---|
| 9-12 Des | Finalisasi topik, pra-pemrosesan, eksplorasi data |
| 13-17 Des | Implementasi K-Means dari nol dan validasi dengan scikit-learn |
| 18-22 Des | Penentuan k, klastering final, interpretasi dan visualisasi |
| 23-27 Des | Penulisan laporan |
| 28-31 Des | Rekaman video presentasi, rapikan kode |
| 1-3 Jan | Review akhir dan pengumpulan |

## 11. Pertanyaan Terbuka

- Apakah klastering dilakukan sekali untuk semua pemain lapangan, atau per posisi (D, M, F)? Usulan awal: satu kali untuk semua, lalu analisis per posisi sebagai tambahan.
- Berapa jumlah anggota kelompok dan pembagian tugasnya (pra-pemrosesan, K-Means, evaluasi, laporan)?
- Apakah topik sudah terdaftar di sheet kelompok?
