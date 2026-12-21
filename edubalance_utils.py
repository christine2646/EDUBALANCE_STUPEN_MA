"""
edubalance_utils.py
Fungsi bersama proyek EduBalance Surabaya (Notebook 1 clustering, Notebook 2 prediksi, aplikasi Streamlit).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import pairwise_distances

BULAN = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7,
         "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12}
JENJANG = ["sd", "smp", "mi", "mts"]
LABEL = {"sd": "SD", "smp": "SMP", "mi": "MI", "mts": "MTs"}
ATRIBUT = ["sekolah", "murid", "guru", "rasio"]


# ----------------------------------------------------------------------------------------------
# A. Pembacaan dan pembersihan data
# ----------------------------------------------------------------------------------------------
def read_raw(path):
    """Membaca CSV (pemisah ';', fallback ','), menormalkan nama kolom, dan memvalidasi kolom wajib."""
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip().lower() for c in df.columns]
    required = ["kecamatan", "kode_kecamatan_bps", "periode", "tahun"] + \
               [f"{j}_{a}" for j in JENJANG for a in ATRIBUT]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")
    return df


def normalize_kecamatan(df):
    """Menyeragamkan ejaan nama kecamatan lewat kode BPS (mis. 'ASEM ROWO' vs 'ASEMROWO').
    Nama kanonik = ejaan yang paling sering muncul untuk kode tersebut."""
    out = df.copy()
    out["kecamatan"] = out["kecamatan"].astype(str).str.strip().str.upper().str.split().str.join(" ")
    canon = out.groupby("kode_kecamatan_bps")["kecamatan"].agg(lambda s: s.value_counts().idxmax())
    out["kecamatan"] = out["kode_kecamatan_bps"].map(canon)
    return out, canon


def add_date(df):
    """Menambahkan kolom `date` (awal bulan) dari kolom `periode` dan `tahun`."""
    out = df.copy()
    bulan = out["periode"].astype(str).str.strip().str.lower().map(BULAN)
    if bulan.isna().any():
        bad = out.loc[bulan.isna(), "periode"].unique().tolist()
        raise ValueError(f"Nama bulan tidak dikenali: {bad}")
    out["date"] = pd.to_datetime(dict(year=out["tahun"].astype(int), month=bulan.astype(int), day=1))
    return out


def check_unique_key(df):
    dup = df.duplicated(["kecamatan", "date"], keep=False)
    if dup.any():
        raise ValueError(f"Ada {int(dup.sum())} baris dengan kunci kecamatan+bulan ganda.")
    return True


def to_long(df):
    """Format long: satu baris = kecamatan x jenjang x bulan.
    `rasio` dihitung ulang = murid/guru (NaN jika guru = 0). `ada_bulan` = jenjang tercatat ada pada bulan itu."""
    parts = []
    for j in JENJANG:
        t = df[["kecamatan", "kode_kecamatan_bps", "date"]].copy()
        t["jenjang"] = j
        for a in ("sekolah", "murid", "guru"):
            t[a] = pd.to_numeric(df[f"{j}_{a}"], errors="coerce").astype(float)
        t["rasio_asli"] = pd.to_numeric(df[f"{j}_rasio"], errors="coerce")
        parts.append(t)
    long = pd.concat(parts, ignore_index=True)
    long["rasio"] = long["murid"] / long["guru"].where(long["guru"] > 0)
    long["ada_bulan"] = (long["sekolah"] > 0) | (long["murid"] > 0) | (long["guru"] > 0)
    long["rasio_tak_terdefinisi"] = long["ada_bulan"] & ~(long["guru"] > 0)
    long["tahun"] = long["date"].dt.year
    long["bulan"] = long["date"].dt.month
    return long.sort_values(["kecamatan", "jenjang", "date"]).reset_index(drop=True)


def detect_frozen_start(df, col="sd_murid", min_change=0.3):
    """Mendeteksi bulan pertama saat data benar-benar berubah. Bulan sebelumnya dianggap 'membeku'
    (nilai identik dengan bulan sebelumnya pada hampir semua kecamatan)."""
    p = df.pivot(index="date", columns="kecamatan", values=col).sort_index()
    frac = p.diff().abs().gt(0).mean(axis=1)
    start = frac[frac >= min_change].index.min()
    return start, frac


def flag_invalid_months(long, start_valid, drop_months=(6,), thr=0.15, win=7):
    """Menandai bulan yang tidak andal secara kota (bukan per kecamatan):
      1) bulan sebelum `start_valid` (data membeku),
      2) bulan anomali tahunan (default Juni: murid turun tajam lalu pulih bulan berikutnya),
      3) anomali agregat: total murid kota per jenjang menyimpang > `thr` dari median tetangga (jendela `win` bulan).
    Bulan yang ditandai TIDAK diinterpolasi; cukup dikeluarkan dari perhitungan fitur."""
    dates = pd.DatetimeIndex(sorted(long["date"].unique()))
    info = pd.DataFrame(index=dates)
    info["hard_beku"] = info.index < pd.Timestamp(start_valid)
    info["hard_bulan"] = info.index.month.isin(drop_months)
    tot = long.groupby(["date", "jenjang"])["murid"].sum().unstack().reindex(info.index)
    cand = tot.copy()
    cand.loc[(info["hard_beku"] | info["hard_bulan"]).values] = np.nan
    med = cand.rolling(win, center=True, min_periods=3).median()
    dev = (cand - med).abs() / med
    flag = dev.gt(thr)
    info["jenjang_anomali"] = flag.apply(lambda r: ",".join(r.index[r.values]), axis=1)
    info["anomali_agregat"] = flag.any(axis=1)

    def _reason(row):
        r = []
        if row["hard_beku"]:
            r.append("data membeku (awal 2022)")
        if row["hard_bulan"]:
            r.append("bulan anomali tahunan")
        if row["jenjang_anomali"]:
            r.append("anomali agregat: " + row["jenjang_anomali"])
        return "; ".join(r)

    info["alasan"] = info.apply(_reason, axis=1)
    info["valid"] = ~(info["hard_beku"] | info["hard_bulan"] | info["anomali_agregat"])
    return info


# ----------------------------------------------------------------------------------------------
# B. Pembentukan fitur clustering (level kecamatan)
# ----------------------------------------------------------------------------------------------
FEATURE_GROUPS = {
    "A_skala": ["log_total_sekolah", "log_total_murid", "log_total_guru"] + [f"log_sekolah_{j}" for j in JENJANG],
    "B_kapasitas": ["murid_per_sekolah_total", "guru_per_sekolah_total", "rasio_gabungan"]
                   + [f"mps_{j}" for j in JENJANG] + [f"gps_{j}" for j in JENJANG] + ["mps_madrasah", "gps_madrasah"],
    "C_distribusi": [f"pct_{a}_{j}" for a in ("sekolah", "murid", "guru") for j in JENJANG],
    "D_ketimpangan": [f"rasio_{j}" for j in JENJANG] + ["rasio_madrasah", "rasio_std_jenjang", "rasio_cv_jenjang"],
    "E_perkembangan": ["hist_rasio_std", "hist_rasio_cv", "hist_rasio_slope", "hist_cv_rasio_sd",
                       "hist_cv_rasio_smp", "growth_murid", "growth_guru"],
    "F_struktur": ["punya_mi", "punya_mts", "punya_madrasah", "n_jenjang"],
}
# Fitur dengan NaN struktural (jenjang tidak ada): hanya dipakai untuk profiling, bukan clustering.
PROFILE_ONLY = ["rasio_mi", "rasio_mts", "mps_mi", "mps_mts", "gps_mi", "gps_mts"]
# Nilai asli (bukan log) untuk interpretasi: rata-rata bulanan dalam jendela.
PROFILE_RAW = ["total_sekolah", "total_murid", "total_guru"] + \
              [f"{a}_{j}" for a in ("sekolah", "murid", "guru") for j in JENJANG]
FEATURE_TO_GROUP = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
CANDIDATE_FEATURES = [f for fs in FEATURE_GROUPS.values() for f in fs if f not in PROFILE_ONLY]


def _slope_per_year(s):
    s = s.dropna()
    if len(s) < 6:
        return np.nan
    t = (s.index - s.index.min()).days.values / 365.25
    if np.ptp(t) == 0:
        return np.nan
    return float(np.polyfit(t, s.values, 1)[0])


def _group_slope(series):
    out = {}
    for kec, s in series.groupby(level="kecamatan"):
        out[kec] = _slope_per_year(s.droplevel("kecamatan"))
    return pd.Series(out, dtype=float)


def build_cluster_features(long, valid_dates, start, end, min_share=0.5):
    """Membentuk matriks fitur per kecamatan dari bulan VALID dalam jendela [start, end].
    Hanya informasi dalam jendela yang dipakai (tidak ada informasi di luar jendela).
    Mengembalikan (DataFrame fitur dengan indeks kecamatan, jumlah bulan valid)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    valid_dates = pd.DatetimeIndex(valid_dates)
    w = long[(long["date"] >= start) & (long["date"] <= end) & long["date"].isin(valid_dates)]
    n_months = int(w["date"].nunique())
    if n_months < 6:
        raise ValueError(f"Jendela {start.date()}..{end.date()} hanya memuat {n_months} bulan valid (minimal 6).")
    kecs = sorted(w["kecamatan"].unique())

    def wide(col):
        t = w.set_index(["kecamatan", "date", "jenjang"])[col].unstack("jenjang")
        return t.reindex(columns=JENJANG)

    S, M, G = wide("sekolah"), wide("murid"), wide("guru")

    # Ketersediaan struktural: jenjang dianggap ada jika tercatat ada pada >= min_share bulan valid.
    ada = (w.assign(ada=w["ada_bulan"].astype(float))
             .groupby(["kecamatan", "jenjang"])["ada"].mean().unstack("jenjang")
             .reindex(index=kecs, columns=JENJANG).fillna(0.0))
    punya = (ada >= min_share).astype(int)
    mask = punya.reindex(S.index.get_level_values("kecamatan")).values
    S, M, G = S.fillna(0) * mask, M.fillna(0) * mask, G.fillna(0) * mask   # jenjang tidak ada -> jumlah 0 (nol sah)

    Stot, Mtot, Gtot = S.sum(axis=1), M.sum(axis=1), G.sum(axis=1)
    Gpos = Gtot.where(Gtot > 0)
    Spos = Stot.where(Stot > 0)
    R = M.div(G.where(G > 0))                  # rasio per jenjang; NaN bila jenjang tidak ada / guru = 0
    mad = ["mi", "mts"]
    mS, mM, mG = S[mad].sum(axis=1), M[mad].sum(axis=1), G[mad].sum(axis=1)

    mon = pd.DataFrame(index=S.index)
    mon["total_sekolah"], mon["total_murid"], mon["total_guru"] = Stot, Mtot, Gtot
    mon["log_total_sekolah"] = np.log1p(Stot)
    mon["log_total_murid"] = np.log1p(Mtot)
    mon["log_total_guru"] = np.log1p(Gtot)
    mon["murid_per_sekolah_total"] = Mtot / Spos
    mon["guru_per_sekolah_total"] = Gtot / Spos
    mon["rasio_gabungan"] = Mtot / Gpos
    for j in JENJANG:
        Sj = S[j].where(S[j] > 0)
        mon[f"sekolah_{j}"], mon[f"murid_{j}"], mon[f"guru_{j}"] = S[j], M[j], G[j]
        mon[f"log_sekolah_{j}"] = np.log1p(S[j])
        mon[f"mps_{j}"] = M[j] / Sj
        mon[f"gps_{j}"] = G[j] / Sj
        mon[f"pct_sekolah_{j}"] = S[j] / Spos
        mon[f"pct_murid_{j}"] = M[j] / Mtot.where(Mtot > 0)
        mon[f"pct_guru_{j}"] = G[j] / Gpos
        mon[f"rasio_{j}"] = R[j]
    mS_pos = mS.where(mS > 0)
    mon["mps_madrasah"] = mM / mS_pos
    mon["gps_madrasah"] = mG / mS_pos
    mon["rasio_madrasah"] = mM / mG.where(mG > 0)
    cnt = R.notna().sum(axis=1)
    mon["rasio_std_jenjang"] = R.std(axis=1, ddof=0).where(cnt >= 2)
    mon["rasio_cv_jenjang"] = mon["rasio_std_jenjang"] / R.mean(axis=1)

    feat = mon.groupby(level="kecamatan").mean()          # rata-rata bulan valid dalam jendela

    # Dinamika dalam jendela (rasio_gabungan rata-rata historis sudah = fitur `rasio_gabungan`).
    rg = mon["rasio_gabungan"]
    feat["hist_rasio_std"] = rg.groupby(level="kecamatan").std(ddof=0)
    feat["hist_rasio_cv"] = feat["hist_rasio_std"] / feat["rasio_gabungan"]
    feat["hist_rasio_slope"] = _group_slope(rg)                       # perubahan rasio per tahun
    for j in ("sd", "smp"):
        gj = mon[f"rasio_{j}"].groupby(level="kecamatan")
        feat[f"hist_cv_rasio_{j}"] = gj.std(ddof=0) / gj.mean()
    feat["growth_murid"] = _group_slope(np.log(Mtot.where(Mtot > 0)))  # laju pertumbuhan log-murid per tahun
    feat["growth_guru"] = _group_slope(np.log(Gpos))

    feat["punya_mi"], feat["punya_mts"] = punya["mi"], punya["mts"]
    feat["punya_madrasah"] = ((punya["mi"] + punya["mts"]) > 0).astype(int)
    feat["n_jenjang"] = punya.sum(axis=1)
    feat.index.name = "kecamatan"
    return feat.sort_index(), n_months


# ----------------------------------------------------------------------------------------------
# C. Model: K-Medoids (PAM) dan pembungkus model clustering
# ----------------------------------------------------------------------------------------------
class KMedoidsPAM(BaseEstimator, ClusterMixin):
    """K-Medoids dengan algoritma PAM (fase BUILD + fase SWAP). Deterministik; `random_state` hanya untuk
    kompatibilitas API. Cocok untuk data kecil (n puluhan - ratusan)."""

    def __init__(self, n_clusters=3, metric="euclidean", max_iter=100, random_state=42):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, k = X.shape[0], int(self.n_clusters)
        if k < 1 or k > n:
            raise ValueError("n_clusters harus di antara 1 dan jumlah sampel")
        D = pairwise_distances(X, metric=self.metric)
        medoids = [int(np.argmin(D.sum(axis=1)))]                       # BUILD
        while len(medoids) < k:
            nearest = D[:, medoids].min(axis=1)
            gain = np.maximum(nearest[:, None] - D, 0.0).sum(axis=0)
            gain[medoids] = -np.inf
            medoids.append(int(np.argmax(gain)))
        medoids = np.array(medoids)
        cost = D[:, medoids].min(axis=1).sum()
        for _ in range(self.max_iter):                                   # SWAP
            best_cost, best_i, best_h = cost, None, None
            for i in range(k):
                for h in range(n):
                    if h in medoids:
                        continue
                    cand = medoids.copy()
                    cand[i] = h
                    c = D[:, cand].min(axis=1).sum()
                    if c < best_cost - 1e-12:
                        best_cost, best_i, best_h = c, i, h
            if best_i is None:
                break
            medoids[best_i] = best_h
            cost = best_cost
        self.medoid_indices_ = medoids
        self.cluster_centers_ = X[medoids]
        self.labels_ = D[:, medoids].argmin(axis=1)
        self.inertia_ = float(cost)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return pairwise_distances(X, self.cluster_centers_, metric=self.metric).argmin(axis=1)


class ClusterModel:
    """Pembungkus model clustering agar semua algoritma punya antarmuka `predict` yang sama.
    Agglomerative tidak punya `predict`; untuk data baru dipakai nearest-centroid pada ruang terstandardisasi
    (pendekatan, bukan hasil re-clustering)."""

    def __init__(self, algo, variant, k, estimator, feature_names, raw_to_final=None, cluster_names=None):
        self.algo, self.variant, self.k = algo, variant, k
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.raw_to_final = dict(raw_to_final or {})
        self.cluster_names = dict(cluster_names or {})
        self.raw_ids_, self.centroids_raw_ = None, None

    def set_centroids(self, Xs, raw_labels):
        Xs, raw_labels = np.asarray(Xs, float), np.asarray(raw_labels)
        self.raw_ids_ = sorted(int(c) for c in np.unique(raw_labels))
        self.centroids_raw_ = np.vstack([Xs[raw_labels == c].mean(axis=0) for c in self.raw_ids_])
        return self

    def predict_raw(self, Xs):
        Xs = np.asarray(Xs, float)
        if hasattr(self.estimator, "predict"):
            return np.asarray(self.estimator.predict(Xs)).astype(int)
        d = pairwise_distances(Xs, self.centroids_raw_)
        return np.array(self.raw_ids_)[d.argmin(axis=1)].astype(int)

    def predict(self, Xs):
        raw = self.predict_raw(Xs)
        return np.array([self.raw_to_final.get(int(r), int(r)) for r in raw])

    def predict_names(self, Xs):
        return [self.cluster_names.get(int(c), str(c)) for c in self.predict(Xs)]
