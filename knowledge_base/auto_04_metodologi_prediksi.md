# Metodologi prediksi rasio murid-guru
Model: XGBoost Regressor. Target: perubahan rasio enam bulan ke depan (Delta_Ratio = Ratio(t+6) - Ratio(t)).
Prediksi rasio = rasio saat ini + prediksi perubahan.
Unit: kombinasi kecamatan x jenjang (112 deret). Data 2022-01-01 sampai 2026-10-01.
Fitur: kondisi saat ini, lag rasio (1, 2, 3, 6, 12 bulan) dan lag jumlah, perubahan/pertumbuhan, statistik rolling, kalender, jenjang, kecamatan.
Validasi: split temporal dengan purging; periode latih ['2022-01-01', '2024-06-01'], validasi ['2024-12-01', '2025-05-01'], uji ['2025-11-01', '2026-04-01'].
Baseline pembanding: persistence (rasio masa depan dianggap sama dengan rasio saat ini). Gunakan tool get_model_performance untuk hasil evaluasi aktual.
Penjelasan: SHAP menunjukkan kontribusi fitur terhadap keluaran model dan bukan hubungan sebab-akibat.
Prediksi terbaru dibuat dari bulan 2026-10-01 untuk bulan 2027-04-01.
