# Plan: K-Means Gaya Bermain Pemain Premier League

Sumber: `PRD.md`. Deadline pengumpulan: 3 Januari 2026 (program, laporan, video).

## Keputusan awal (asumsi sampai ada jawaban)

- Klastering sekali untuk semua pemain lapangan (D, M, F), lalu analisis per posisi sebagai tambahan.
- Kiper dibuang, filter `minutesPlayed >= 450`.
- Struktur repo mengikuti PRD bagian 7.

## Fase 0: Setup (9-12 Des)

1. Buat struktur folder: `data/`, `src/`, `outputs/`, `main.py`, `requirements.txt`.
2. `requirements.txt`: numpy, pandas, matplotlib, scikit-learn.
3. Salin CSV ke `data/` (path relatif).
4. Eksplorasi: cek encoding `latin-1`, missing, distribusi menit dan posisi.

## Fase 1: Pra-pemrosesan, `src/preprocessing.py` (9-12 Des)

1. `load_data(path)` dengan `encoding='latin-1'`.
2. Buang `position == 'G'`, filter menit >= 450 (target kira-kira 379 sebelum kiper keluar).
3. Hitung per 90 untuk fitur hitungan, fitur persentase dipakai apa adanya.
4. Tangani missing: buang `goalsPrevented`; pakai `shotsOnTarget` dan `keyPasses` sebagai ganti xG/xA (atau median posisi).
5. Pilih ~25 fitur dari 5 kelompok (PRD 4.2). `rating`, `position`, nama, klub tidak jadi fitur.
6. Buang satu dari tiap pasangan fitur dengan korelasi > 0,9.
7. Standardisasi z-score. Simpan `position` dan nama terpisah untuk evaluasi.

## Fase 2: K-Means dari nol, `src/kmeans.py` (13-17 Des)

1. Kelas `KMeansScratch`: init k-means++, assign, update, berhenti saat centroid tidak berubah atau max iter.
2. `n_init` restart, ambil inertia terendah, `random_state` tetap.
3. Tangani klaster kosong (re-seed ke titik terjauh).
4. Validasi vs `sklearn.cluster.KMeans`: inertia selisih kecil, label sebanding (ARI mendekati 1).

## Fase 3: Evaluasi, `src/evaluation.py` (18-22 Des)

1. Loop k = 2..10: hitung inertia dan silhouette.
2. Pilih k dengan kombinasi elbow, silhouette, dan keterinterpretasian. Catat alasannya.
3. Tabel silang klaster x posisi resmi.
4. Daftar pemain hibrida (klaster tidak lazim untuk posisinya) dengan contoh.
5. Uji stabilitas: ARI antar seed berbeda.
6. Opsional: fungsi 5 pemain paling mirip.

## Fase 4: Visualisasi dan interpretasi, `src/visualization.py` (18-22 Des)

1. Plot elbow dan silhouette.
2. Heatmap profil klaster dan fitur pembeda teratas.
3. Scatter PCA 2D berwarna per klaster (sumbu, judul, legenda lengkap).
4. Beri label peran tiap klaster (hasil interpretasi manual).
5. Simpan semua ke `outputs/`.

## Fase 5: `main.py` (sejalan Fase 2-4)

Satu perintah menjalankan alur penuh: load, preprocess, pilih k, klastering final, evaluasi, simpan output. Seed tetap.

## Fase 6: Laporan (23-27 Des)

Latar belakang, teori K-Means, dataset dan pra-pemrosesan, hasil dan analisis (alasan pemilihan k, label klaster, hibrida, stabilitas, keterbatasan), kesimpulan, kontribusi anggota.

## Fase 7: Video dan finalisasi (28 Des - 3 Jan)

1. Rekam video: masalah, teknik, demo kode, hasil, kesimpulan. Tiap anggota bisa menjelaskan algoritma.
2. Rapikan kode, jalankan ulang dari awal untuk cek reproduksibilitas.
3. Review akhir dan kumpulkan.

## Kriteria selesai

- Inertia K-Means sendiri hampir sama dengan scikit-learn.
- k dipilih dengan alasan kuantitatif dan kualitatif.
- Tiap klaster punya label peran yang didukung data.
- ARI tinggi antar seed.
- Laporan dan video menjelaskan teknik.

## Risiko utama

Encoding salah (pakai latin-1), silhouette rendah (jelaskan gaya bermain sebagai spektrum), topik bentrok dengan kelompok lain (cek sheet).

## Pertanyaan terbuka

- Jumlah anggota dan pembagian tugas?
- Topik sudah terdaftar di sheet kelompok?
- Konfirmasi: klastering sekali untuk semua posisi?
