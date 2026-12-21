# Definisi indikator
Rasio murid-guru = jumlah murid dibagi jumlah guru pada suatu jenjang dan kecamatan (satuan: murid per guru).
Pada proyek ini rasio SELALU dihitung ulang dari kolom jumlah murid dan jumlah guru karena kolom rasio asli pada dataset sumber
memiliki format desimal yang tidak konsisten.
Jenjang: SD, SMP (sekolah umum), MI (Madrasah Ibtidaiyah), MTs (Madrasah Tsanawiyah).
Jenjang tidak tersedia: bila jumlah sekolah suatu jenjang di kecamatan adalah 0, jenjang itu tidak ada di kecamatan tersebut; nilai 0 adalah nilai sah, bukan data hilang, dan rasionya tidak didefinisikan.
Rasio tidak valid: rasio tidak dihitung bila guru kurang dari ambang, murid di bawah ambang kestabilan, atau di luar rentang yang ditetapkan model (ambang adalah asumsi teknis proyek, bukan standar kebijakan).
Tidak ada ambang standar resmi rasio murid-guru yang disertakan dalam dataset ini.
Ketimpangan antarjenjang dalam clustering diukur dengan simpangan baku, koefisien variasi (CV), dan selisih rasio tertinggi-terendah antar jenjang yang rasionya valid dalam satu kecamatan.
