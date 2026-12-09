# CHECKPOINT

Terakhir diperbarui: 2026-12-09

## Status

- [x] PRD.md dibaca
- [x] plan.md ditulis
- [x] CHECKPOINT.md ditulis
- [x] Fase 0: setup struktur repo dan data (selesai)
- [x] Fase 1: preprocessing (selesai, `src/preprocessing.py`)
- [x] Fase 2: K-Means dari nol + validasi sklearn (selesai, `src/kmeans.py`)
- [x] Fase 3: penentuan k dan evaluasi (selesai, `src/evaluation.py`; k=4 dipilih sementara)
- [x] Fase 4: visualisasi dan label klaster (selesai, `src/visualization.py`)
- [x] Fase 5: main.py (selesai; `python main.py` ~ beberapa menit, hasil ke `outputs/`)
- [x] Fase 6: laporan (draf `LAPORAN.md`; bagian kontribusi anggota masih kosong)
- [ ] Fase 7: video dan pengumpulan

## Ringkasan proyek

K-Means clustering gaya bermain pemain Premier League 2025/26 (517 pemain, 99 kolom). Python, NumPy untuk implementasi sendiri, scikit-learn hanya untuk pembanding, PCA, dan metrik. Deadline 3 Januari 2026.

## Fakta penting

- CSV wajib dibaca `encoding='latin-1'`.
- Buang kiper, filter menit >= 450, fitur per 90, z-score.
- `goalsPrevented` dibuang; `expectedGoals`/`expectedAssists` diganti `shotsOnTarget`/`keyPasses` atau median posisi.
- Uji k = 2..10 (elbow + silhouette), stabilitas dengan ARI antar seed.

## Keputusan terbuka

- Jumlah anggota dan pembagian tugas.
- Topik sudah terdaftar di sheet kelompok atau belum.
- Asumsi sementara: klastering sekali untuk semua pemain lapangan.

## Catatan

- Fase 0: folder `src/`, `outputs/`, `requirements.txt` dibuat; dependensi terpasang (Python 3.14.7). CSV sudah ada di `data/`.
- Eksplorasi: 517x99, 20 klub; menit>=450 = 379 pemain, tanpa kiper = 353 (M 154, D 134, F 65). Missing sesuai PRD. 24 kolom fitur kandidat semuanya ada dan tanpa NaN. Tidak ada nama rusak dengan latin-1.
- Jadwal di PRD memakai tahun 2025 (9 Des 2025 - 3 Jan 2026), sedangkan tanggal sistem saat ini 2026-12-09. Tolong cek tanggal deadline yang benar.

- Fase 1: `prepare()` mengembalikan meta, X_raw, X (z-score), features, dropped. 353 pemain, 22 fitur. Dibuang karena r>0.9: `shotsOnTarget` (dgn totalShots, 0.91) dan `touches` (dgn accuratePasses, 0.94). Xg/xA tidak dipakai sama sekali, jadi tidak perlu imputasi. Jalankan `python src/preprocessing.py` untuk cek.

- Fase 2: `KMeansScratch(k, n_init, max_iter, tol, random_state)` + `validate_against_sklearn`. Selisih inertia relatif vs sklearn (n_init=10, seed 42): <=2e-3 untuk k=2..8, 1.1e-2 di k=9 (versi sendiri justru lebih rendah), 1.6e-3 di k=10. ARI label: 0.99 (k=2), 0.96 (k=3), 0.94 (k=4), 0.93 (k=5), 0.87 (k=6), turun ke 0.55-0.88 untuk k>=7 karena beda optimum lokal. Jalankan `python src/kmeans.py`.

- Fase 3: fungsi `sweep_k`, `crosstab_position`, `find_hybrids`, `stability_ari`, `cluster_profile`, `top_features`, `similar_players`. Jalankan `python src/evaluation.py`.
- Hasil sweep (seed 42, n_init 20), silhouette / ARI rata-rata 10 seed / ARI minimum: k=2 0.236/0.995/0.989; k=3 0.210/0.909/0.811; k=4 0.174/0.971/0.940; k=5 0.173/0.844/0.565; k=6 0.154/0.859/0.762; k>=8 klaster terkecil hanya 3 pemain (outlier) dan ARI <=0.76.
- Keputusan sementara k=4: silhouette turun landai (tidak ada puncak tajam, elbow samar), ARI paling stabil setelah k=2, klaster terkecil 51 pemain, dan bisa diberi label: (0) kreator/winger (keyPasses, dribbles; 81 pemain, 60 M), (1) gelandang pemutus/bek sayap (tackles, interceptions; 147), (2) bek tengah (clearances, aerial; 74), (3) penyerang (goals, shots; 51). k=2 trivial, k=5 memecah kreator tetapi tidak stabil (ARI min 0.565). Silhouette rendah (~0.17) -> jelaskan gaya bermain sebagai spektrum.
- Catatan: hanya sedikit klaster murni per posisi; klaster 1 campuran D (61) dan M (85) -> bahan analisis hibrida.

- Fase 4/5: `main.py` menjalankan validasi, sweep k, klastering final (k=4, n_init=50, seed 42), profil, tabel silang, hibrida (11 pemain, porsi posisi <15%), ARI (rata-rata 0.971, min 0.940), pemain mirip. Output: elbow_silhouette.png, heatmap_profil.png, pca_klaster.png, CSV (sweep_k, validasi_sklearn, profil_klaster, tabel_silang_posisi, pemain_hibrida, klaster_pemain). PCA 2 komponen = 50.9% variansi.
- Label dipasang otomatis lewat aturan di `name_clusters` (fitur tertinggi), bukan indeks klaster tetap.
- ENCODING: berkas ternyata cp1252, bukan murni latin-1 (byte 0x9A = š). `load_data` memakai cp1252 + html.unescape (nama klub 'Brighton &amp; Hove Albion'). Huruf č/ć/đ sudah jadi '?' di berkas aslinya, tidak bisa dipulihkan. Perbarui PRD/laporan.
- Klaster 1 (147 pemain) profilnya lemah (z-score mendekati 0, hanya tackles +0.7): lebih jujur disebut "gelandang/bek sayap serbaguna" daripada "pemutus serangan". Putuskan label final di laporan.
- Console Windows menampilkan nama berakson sebagai '?'/'�'; berkas CSV output ditulis utf-8-sig, aman dibuka di Excel.

## Langkah berikutnya

Isi kontribusi anggota di LAPORAN.md, lalu Fase 7: video presentasi dan cek akhir (jalankan ulang `python main.py`). Opsional: konversi LAPORAN.md ke Word/PDF.
