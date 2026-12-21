# K-Means Posisi Pemain Premier League 2025/26 (versi 6 variabel)

Versi ringkas dari tugas besar K-Means. Pemain dikelompokkan memakai **6 variabel per 90 menit**, k = 3.

| Aspek | Variabel |
|---|---|
| Serangan | goals |
| Kreasi | keyPasses |
| Distribusi | accuratePasses |
| Bertahan | tackles, clearances |
| Duel | aerialDuelsWon |

Data: 353 pemain lapangan (menit main >= 450, tanpa kiper). Semua variabel di-z-score; korelasi maksimum antar variabel 0,61.

## Hasil (seed 42)

| Klaster | Peran (interpretasi) | Isi menurut posisi resmi |
|---|---|---|
| 0 | Bek / penjaga lini | 85 D, 5 M |
| 1 | Gelandang / serbaguna | 48 D, 131 M, 17 F |
| 2 | Penyerang | 48 F, 18 M, 1 D |

- Silhouette 0,276.
- Kesesuaian dengan posisi resmi 74,8%; stabilitas ARI rata-rata 0,992.
- Posisi resmi tidak dipakai sebagai input, hanya untuk perbandingan.

Video dokumentasi: _(tautan ditambahkan di sini)_

## Menjalankan

```bash
pip install -r requirements.txt
python main.py
```

Tabel hasil ditulis ke `outputs/csv/` dan grafik ke `outputs/grafik/`.
