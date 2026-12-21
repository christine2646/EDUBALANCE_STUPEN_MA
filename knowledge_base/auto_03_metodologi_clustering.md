# Metodologi clustering
Algoritma: K-Means dengan 2 cluster (random_state=42, n_init=100).
Unit analisis: 31 kecamatan. Kondisi saat ini = rata-rata 12 bulan terakhir (2025-11-01 sampai 2026-10-01).
Fitur terpilih: mi_sekolah, total_murid, rasio_sd, murid_per_guru, prop_murid_sd, prop_murid_smp, rasio_rata2_antarjenjang, rasio_cv_antarjenjang, rasio_hist_cv, pertumbuhan_murid_pct.
Kelompok fitur kandidat: skala, kapasitas, distribusi, ketimpangan antarjenjang, dan stabilitas (riwayat).
Preprocessing: imputasi median, log1p pada variabel jumlah yang sangat menceng (mi_sekolah), winsorizing IQR (pengali 3.0), StandardScaler.
Pemilihan jumlah cluster: peringkat rata-rata silhouette, davies-bouldin, calinski-harabasz, ARI seed, ARI resampling; ukuran cluster >= 3. Nama cluster dibuat otomatis dari z-score karakteristik aktual (z-score rata-rata cluster pada indikator deskriptor; ambang |z| >= 0.50).
Nama cluster: {"0": "Cluster 0: karakteristik mendekati rata-rata kota", "1": "Cluster 1: rasio murid-guru relatif tinggi + rasio cenderung turun"}.
Ukuran cluster: {"0": 22, "1": 9}.
Cluster bersifat deskriptif dan bukan penilaian mutu pendidikan.
