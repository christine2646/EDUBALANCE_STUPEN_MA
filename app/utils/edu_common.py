"""EduBalance Surabaya - modul bersama (dipakai Notebook 1-4 dan aplikasi Streamlit).

Isi modul:
  1. Konfigurasi path proyek dan konstanta dataset.
  2. Pembacaan + pembersihan dataset mentah (data mentah TIDAK diubah di disk).
  3. Pembangunan fitur clustering tingkat kecamatan.
  4. Transformer preprocessing kustom (harus berada di modul agar model Joblib dapat dimuat ulang).
  5. Utilitas memuat artefak clustering dan memprediksi cluster data baru.

Modul ini sengaja tidak memiliki efek samping saat di-import (tidak membuat folder).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# --------------------------------------------------------------------------------------
# 1. PATH DAN KONSTANTA
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("EDUBALANCE_ROOT", Path(__file__).resolve().parents[2])).resolve()

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_CLUSTERING = MODELS_DIR / "clustering"
MODELS_PREDICTION = MODELS_DIR / "prediction"
MODELS_LLM = MODELS_DIR / "llm"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUT_CLUSTERING = OUTPUTS_DIR / "clustering"
OUT_PREDICTION = OUTPUTS_DIR / "prediction"
OUT_LLM = OUTPUTS_DIR / "llm"
APP_DIR = PROJECT_ROOT / "app"
KB_DIR = PROJECT_ROOT / "knowledge_base"

# Nama berkas dataset mentah (dapat diganti lewat variabel lingkungan EDUBALANCE_RAW_CSV).
RAW_FILENAME = "new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv"
CSV_SEP = ";"

PROCESSED_WIDE = DATA_PROCESSED / "education_clean_wide.csv"
DATA_QUALITY_JSON = DATA_PROCESSED / "data_quality_report.json"
PANEL_CSV = DATA_PROCESSED / "panel_features.csv"

CLUSTER_PATHS = {
    "kmeans": MODELS_CLUSTERING / "kmeans_model.joblib",
    "preprocessor": MODELS_CLUSTERING / "preprocessing_pipeline.joblib",
    "scaler": MODELS_CLUSTERING / "scaler.joblib",
    "features": MODELS_CLUSTERING / "feature_list.json",
    "metadata": MODELS_CLUSTERING / "clustering_metadata.json",
    "labels": OUT_CLUSTERING / "cluster_labels.csv",
    "features_table": OUT_CLUSTERING / "clustering_features.csv",
    "profile": OUT_CLUSTERING / "cluster_profile.csv",
    "profile_selected": OUT_CLUSTERING / "cluster_profile_selected_wide.csv",
    "evaluation": OUT_CLUSTERING / "clustering_evaluation.csv",
    "stability": OUT_CLUSTERING / "clustering_stability.csv",
    "narratives": OUT_CLUSTERING / "cluster_narratives.json",
    "pca": OUT_CLUSTERING / "cluster_pca_coordinates.csv",
}

JENJANG: List[str] = ["sd", "smp", "mi", "mts"]
JENJANG_LABEL: Dict[str, str] = {"sd": "SD", "smp": "SMP", "mi": "MI", "mts": "MTs"}
COUNT_TYPES: List[str] = ["sekolah", "murid", "guru"]
COUNT_COLUMNS: List[str] = [f"{j}_{k}" for j in JENJANG for k in COUNT_TYPES]
ID_COLUMNS = ["kode_kecamatan_bps", "kecamatan", "date", "tahun", "bulan"]

MONTH_MAP = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
}

# Ambang validitas rasio. NILAI INI ASUMSI MODEL (bukan standar kebijakan) dan dapat diubah.
MIN_MURID_FOR_RATIO = 30      # jenjang dengan murid < ambang dianggap terlalu kecil untuk rasio yang stabil
MIN_GURU_FOR_RATIO = 1
RATIO_VALID_RANGE = (1.0, 100.0)
IMPUTE_LIMIT_MONTHS = 3       # interpolasi hanya untuk celah pendek (bulan hilang / baris nol-semua)

REQUIRED_COLUMNS = (
    ["kode_kecamatan_bps", "kecamatan", "periode", "tahun"]
    + COUNT_COLUMNS
    + [f"{j}_rasio" for j in JENJANG]
)

_THOUSAND_PATTERN = r"^\d+\.\d{1,3}$"


def ensure_project_dirs() -> None:
    """Membuat struktur folder proyek (aman dipanggil berulang)."""
    for p in [DATA_RAW, DATA_PROCESSED, MODELS_CLUSTERING, MODELS_PREDICTION, MODELS_LLM,
              OUT_CLUSTERING, OUT_PREDICTION, OUT_LLM, APP_DIR / "components", APP_DIR / "utils", KB_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "edubalance") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# --------------------------------------------------------------------------------------
# JSON / versi library
# --------------------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def save_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def load_json(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas JSON tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def library_versions(names: Sequence[str] = ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "joblib")) -> Dict[str, str]:
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "tidak terpasang"
    return out


def safe_div(num, den) -> pd.Series:
    """Pembagian aman: pembagi nol/NaN menghasilkan NaN, bukan inf."""
    n = num if isinstance(num, pd.Series) else pd.Series(num)
    d = den if isinstance(den, pd.Series) else pd.Series(den, index=n.index)
    d = d.astype(float)
    out = n.astype(float) / d.where(d != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def normalize_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


# --------------------------------------------------------------------------------------
# 2. PEMBACAAN DAN PEMBERSIHAN DATA
# --------------------------------------------------------------------------------------
def locate_raw_csv(explicit: Optional[os.PathLike] = None) -> Path:
    """Mencari dataset mentah. Urutan: argumen, env EDUBALANCE_RAW_CSV, data/raw/RAW_FILENAME, satu-satunya CSV di data/raw."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("EDUBALANCE_RAW_CSV"):
        candidates.append(Path(os.environ["EDUBALANCE_RAW_CSV"]))
    candidates.append(DATA_RAW / RAW_FILENAME)
    for c in candidates:
        if c.exists():
            return c
    csvs = sorted(DATA_RAW.glob("*.csv")) if DATA_RAW.exists() else []
    if len(csvs) == 1:
        return csvs[0]
    raise FileNotFoundError(
        "Dataset mentah tidak ditemukan. Letakkan berkas CSV di "
        f"'{DATA_RAW}' dengan nama '{RAW_FILENAME}', atau set variabel lingkungan EDUBALANCE_RAW_CSV."
    )


def read_raw_csv(path: os.PathLike) -> pd.DataFrame:
    """Membaca CSV mentah sebagai string (agar format angka yang rusak dapat diaudit)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {path}")
    df = pd.read_csv(path, sep=CSV_SEP, dtype=str, encoding="utf-8-sig")
    if df.shape[1] == 1:  # pemisah bukan ';'
        df = pd.read_csv(path, sep=",", dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada di dataset: {missing}. Kolom tersedia: {list(df.columns)}")
    return df


def parse_count_value(value) -> float:
    """Mengubah teks jumlah menjadi angka.

    Dataset memiliki baris (periode Juni 2022) dengan pemisah ribuan yang terbaca sebagai desimal:
    '5.075' -> 5075, '2.85' -> 2850, '04.03' -> 4030. Aturan: bagian setelah titik dipadatkan menjadi 3 digit.
    """
    if value is None:
        return np.nan
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return np.nan
    if re.match(_THOUSAND_PATTERN, s):
        left, right = s.split(".")
        return float(int(left) * 1000 + int(right.ljust(3, "0")))
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_dataset(raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Membersihkan dataset mentah -> tabel 'wide' (satu baris per kecamatan x bulan) + laporan kualitas.

    Perlakuan utama (data mentah tidak diubah):
      * nama kecamatan dikanonikalkan berdasarkan kode BPS (mis. 'ASEM ROWO' vs 'ASEMROWO');
      * format angka yang rusak diperbaiki (lihat parse_count_value);
      * kolom *_rasio asli disimpan sebagai *_rasio_asli, lalu rasio dihitung ulang = murid / guru;
      * baris yang seluruh jumlahnya nol dianggap 'zero_reported' (data kosong), bukan kondisi nyata;
      * bulan yang tidak ada pada kalender lengkap ditandai 'missing_month';
      * celah pendek diisi interpolasi linier dan diberi tanda is_imputed.
    """
    report: Dict = {}
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    report["n_baris_mentah"] = int(len(df))

    for c in ("kecamatan", "periode"):
        df[c] = df[c].astype(str).str.strip()
    df["kecamatan"] = df["kecamatan"].str.upper().str.replace(r"\s+", " ", regex=True)
    df["kode_kecamatan_bps"] = pd.to_numeric(df["kode_kecamatan_bps"], errors="coerce")
    if df["kode_kecamatan_bps"].isna().any():
        raise ValueError("Ada baris dengan kode_kecamatan_bps tidak valid; periksa dataset.")
    df["kode_kecamatan_bps"] = df["kode_kecamatan_bps"].astype("int64")

    canon = df.groupby("kode_kecamatan_bps")["kecamatan"].agg(lambda s: s.value_counts().idxmax())
    variants = (df.groupby("kode_kecamatan_bps")["kecamatan"].unique()
                .loc[lambda s: s.map(len) > 1].map(list).to_dict())
    report["varian_nama_kecamatan"] = {int(k): v for k, v in variants.items()}
    df["kecamatan"] = df["kode_kecamatan_bps"].map(canon)

    month = df["periode"].str.lower().map(MONTH_MAP)
    if month.isna().any():
        raise ValueError(f"Nama periode tidak dikenali: {sorted(df.loc[month.isna(), 'periode'].unique())}")
    df["tahun"] = pd.to_numeric(df["tahun"], errors="raise").astype(int)
    df["bulan"] = month.astype(int)
    df["date"] = pd.to_datetime(dict(year=df["tahun"], month=df["bulan"], day=1))

    thousand_fixed, negatives, fixed_periods = {}, {}, set()
    for c in COUNT_COLUMNS:
        is_thousand = df[c].astype(str).str.match(_THOUSAND_PATTERN)
        thousand_fixed[c] = int(is_thousand.sum())
        fixed_periods.update(df.loc[is_thousand, "date"].dt.strftime("%Y-%m").unique().tolist())
        df[c] = df[c].map(parse_count_value)
        negatives[c] = int((df[c] < 0).sum())
        df[c] = df[c].where(~(df[c] < 0))
    report["sel_format_ribuan_diperbaiki"] = {k: v for k, v in thousand_fixed.items() if v}
    report["periode_format_ribuan_rusak"] = sorted(fixed_periods)
    report["nilai_negatif_dijadikan_nan"] = {k: v for k, v in negatives.items() if v}

    for j in JENJANG:
        df[f"{j}_rasio_asli"] = pd.to_numeric(df[f"{j}_rasio"], errors="coerce")
    df = df.drop(columns=[f"{j}_rasio" for j in JENJANG])

    report["n_duplikat_baris_identik"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    key = ["kode_kecamatan_bps", "date"]
    report["n_duplikat_kunci_kecamatan_periode"] = int(df.duplicated(key).sum())
    df = df.drop_duplicates(key, keep="last")

    all_zero = df[COUNT_COLUMNS].fillna(0).sum(axis=1) == 0
    df["row_status"] = np.where(all_zero, "zero_reported", "observed")
    df.loc[all_zero, COUNT_COLUMNS] = np.nan
    report["baris_zero_reported"] = (
        df.loc[all_zero, ["kecamatan", "date"]].assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"))
        .to_dict("records")
    )

    static = df.drop_duplicates("kode_kecamatan_bps")[["kode_kecamatan_bps", "kecamatan"]]
    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    grid = pd.MultiIndex.from_product([static["kode_kecamatan_bps"].tolist(), all_dates],
                                      names=["kode_kecamatan_bps", "date"]).to_frame(index=False)
    value_cols = ["row_status"] + COUNT_COLUMNS + [f"{j}_rasio_asli" for j in JENJANG]
    wide = grid.merge(df[["kode_kecamatan_bps", "date"] + value_cols], on=key, how="left")
    wide = wide.merge(static, on="kode_kecamatan_bps", how="left")
    wide["row_status"] = wide["row_status"].fillna("missing_month")
    wide["tahun"] = wide["date"].dt.year
    wide["bulan"] = wide["date"].dt.month
    present = set(df["date"].unique())
    report["bulan_hilang_pada_kalender"] = [d.strftime("%Y-%m") for d in all_dates if d not in present]

    wide = impute_missing_counts(wide)
    for j in JENJANG:
        wide[f"{j}_rasio"] = safe_div(wide[f"{j}_murid"], wide[f"{j}_guru"])

    ordered = (ID_COLUMNS + ["row_status", "is_imputed"] + COUNT_COLUMNS
               + [f"{j}_rasio" for j in JENJANG] + [f"{j}_rasio_asli" for j in JENJANG])
    wide = wide[ordered].sort_values(["kecamatan", "date"]).reset_index(drop=True)

    report["n_kecamatan"] = int(wide["kode_kecamatan_bps"].nunique())
    report["n_periode_kalender"] = int(len(all_dates))
    report["periode_awal"] = all_dates.min().strftime("%Y-%m-%d")
    report["periode_akhir"] = all_dates.max().strftime("%Y-%m-%d")
    report["n_baris_wide"] = int(len(wide))
    report["n_baris_diimputasi"] = int(wide["is_imputed"].sum())
    report["status_baris"] = wide["row_status"].value_counts().to_dict()
    return wide, report


def impute_missing_counts(wide: pd.DataFrame, limit: int = IMPUTE_LIMIT_MONTHS) -> pd.DataFrame:
    """Interpolasi linier (per kecamatan) HANYA untuk baris yang bukan 'observed'. Celah > limit dibiarkan NaN."""
    w = wide.sort_values(["kode_kecamatan_bps", "date"]).reset_index(drop=True).copy()
    mask = w["row_status"] != "observed"
    w["is_imputed"] = mask
    interp = w.groupby("kode_kecamatan_bps")[COUNT_COLUMNS].transform(
        lambda s: s.interpolate(method="linear", limit=limit, limit_area="inside")
    )
    w.loc[mask, COUNT_COLUMNS] = interp.loc[mask, COUNT_COLUMNS].round()
    return w


def load_clean_wide(force_rebuild: bool = False, raw_path: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Memuat tabel bersih dari data/processed; jika belum ada, dibangun dari data mentah lalu disimpan."""
    if PROCESSED_WIDE.exists() and not force_rebuild:
        wide = pd.read_csv(PROCESSED_WIDE, parse_dates=["date"])
        need = set(ID_COLUMNS + ["row_status", "is_imputed"] + COUNT_COLUMNS)
        if need.issubset(wide.columns):
            return wide
    raw = read_raw_csv(locate_raw_csv(raw_path))
    wide, report = clean_dataset(raw)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    wide.to_csv(PROCESSED_WIDE, index=False)
    save_json(report, DATA_QUALITY_JSON)
    return wide


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Tabel wide -> long (kecamatan, jenjang, bulan). `rasio` hanya terisi bila jenjang valid/aktif."""
    base = ["kode_kecamatan_bps", "kecamatan", "date", "tahun", "bulan", "row_status", "is_imputed"]
    frames = []
    for j in JENJANG:
        f = wide[base].copy()
        f["jenjang"] = j
        for k in COUNT_TYPES:
            f[k] = wide[f"{j}_{k}"].to_numpy()
        f["rasio_asli"] = wide[f"{j}_rasio_asli"].to_numpy() if f"{j}_rasio_asli" in wide.columns else np.nan
        frames.append(f)
    long = pd.concat(frames, ignore_index=True)
    long["rasio_hitung"] = safe_div(long["murid"], long["guru"])
    valid = (
        (long["sekolah"] > 0) & (long["guru"] >= MIN_GURU_FOR_RATIO) & (long["murid"] >= MIN_MURID_FOR_RATIO)
        & long["rasio_hitung"].between(*RATIO_VALID_RANGE)
    )
    long["jenjang_aktif"] = valid
    long["rasio"] = long["rasio_hitung"].where(valid)
    return long.sort_values(["kecamatan", "jenjang", "date"]).reset_index(drop=True)


def reconcile_reported_ratio(wide: pd.DataFrame, tol: float = 0.6) -> pd.DataFrame:
    """Membandingkan kolom rasio asli dengan rasio hitung ulang (murid/guru) untuk membuktikan format rasio asli rusak."""
    rows = []
    for j in JENJANG:
        a_s, c_s = wide[f"{j}_rasio_asli"], wide[f"{j}_rasio"]
        m = a_s.notna() & c_s.notna()
        a, c = a_s[m].to_numpy(float), c_s[m].to_numpy(float)
        direct = np.abs(a - c) <= tol
        scaled = np.zeros_like(direct)
        for p in (1, 2, 3, 4):
            scaled |= np.abs(a / (10 ** p) - c) <= tol
        rows.append({
            "jenjang": JENJANG_LABEL[j], "n_dibandingkan": int(m.sum()),
            "cocok_langsung": int(direct.sum()),
            "cocok_setelah_skala_10^k": int((~direct & scaled).sum()),
            "tidak_cocok": int((~direct & ~scaled).sum()),
        })
    return pd.DataFrame(rows)


def consistency_checks(wide: pd.DataFrame) -> pd.DataFrame:
    """Pemeriksaan konsistensi antar-variabel per jenjang."""
    rows = []
    for j in JENJANG:
        s, m, g = wide[f"{j}_sekolah"], wide[f"{j}_murid"], wide[f"{j}_guru"]
        calc = safe_div(m, g)
        rows.append({
            "jenjang": JENJANG_LABEL[j],
            "sekolah_0_tapi_murid_>0": int(((s == 0) & (m > 0)).sum()),
            "sekolah_>0_tapi_murid_0": int(((s > 0) & (m == 0)).sum()),
            "murid_>0_tapi_guru_0": int(((m > 0) & (g == 0)).sum()),
            "guru_>0_tapi_murid_0": int(((g > 0) & (m == 0)).sum()),
            "murid_di_bawah_ambang_rasio": int(((m > 0) & (m < MIN_MURID_FOR_RATIO)).sum()),
            "rasio_di_luar_rentang_valid": int((calc.notna() & ~calc.between(*RATIO_VALID_RANGE)).sum()),
            "baris_jenjang_tidak_tersedia(sekolah=0)": int((s == 0).sum()),
        })
    return pd.DataFrame(rows)


def jenjang_availability(wide: pd.DataFrame) -> pd.DataFrame:
    """Membedakan 'jenjang tidak tersedia' (jumlah sekolah = 0, nilai nol sah) dari 'missing value' (NaN)."""
    rows = []
    for kec, g in wide.groupby("kecamatan"):
        for j in JENJANG:
            s = g[f"{j}_sekolah"]
            n_pos, n_zero, n_nan = int((s > 0).sum()), int((s == 0).sum()), int(s.isna().sum())
            if n_pos == 0:
                status = "tidak_tersedia"
            elif n_zero == 0:
                status = "tersedia"
            else:
                status = "tersedia_sebagian"
            rows.append({"kecamatan": kec, "jenjang": JENJANG_LABEL[j], "bulan_ada_sekolah": n_pos,
                         "bulan_sekolah_nol": n_zero, "bulan_nan": n_nan, "status": status})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. FITUR CLUSTERING
# --------------------------------------------------------------------------------------
GROUP_A, GROUP_B, GROUP_C, GROUP_D, GROUP_E = (
    "A_skala", "B_kapasitas", "C_distribusi", "D_ketimpangan", "E_stabilitas")


def build_cluster_features(wide: pd.DataFrame, window_months: int = 12, as_of=None,
                           min_murid_ratio: int = MIN_MURID_FOR_RATIO,
                           min_history_months_for_growth: int = 24):
    """Membangun fitur clustering per kecamatan dari lima kelompok (A-E).

    Kondisi 'saat ini' = rata-rata `window_months` bulan terakhir (<= as_of) agar pola musiman setahun
    tercakup dan anomali satu bulan tidak mendominasi. Fitur stabilitas memakai seluruh riwayat <= as_of.

    Returns: (features_df [index=kecamatan], groups {fitur: kelompok}, meta)
    """
    d = wide.copy()
    d["date"] = pd.to_datetime(d["date"])
    as_of = pd.Timestamp(as_of) if as_of is not None else d["date"].max()
    d = d[d["date"] <= as_of]
    if d.empty:
        raise ValueError("Tidak ada data pada atau sebelum tanggal as_of.")
    win_start = as_of - pd.DateOffset(months=window_months - 1)
    win = d[d["date"] >= win_start]

    base = win.groupby("kecamatan")[COUNT_COLUMNS].mean()
    F = pd.DataFrame(index=base.index)
    groups: Dict[str, str] = {}

    def add(name: str, values, group: str):
        F[name] = values
        groups[name] = group

    # A. Skala pendidikan
    for j in JENJANG:
        for k in COUNT_TYPES:
            add(f"{j}_{k}", base[f"{j}_{k}"], GROUP_A)
    for k in COUNT_TYPES:
        add(f"total_{k}", base[[f"{j}_{k}" for j in JENJANG]].sum(axis=1), GROUP_A)

    # B. Kapasitas
    for j in JENJANG:
        ok = (base[f"{j}_guru"] > 0) & (base[f"{j}_murid"] >= min_murid_ratio) & (base[f"{j}_sekolah"] > 0)
        add(f"rasio_{j}", safe_div(base[f"{j}_murid"], base[f"{j}_guru"]).where(ok), GROUP_B)
    add("murid_per_sekolah", safe_div(F["total_murid"], F["total_sekolah"]), GROUP_B)
    add("guru_per_sekolah", safe_div(F["total_guru"], F["total_sekolah"]), GROUP_B)
    add("murid_per_guru", safe_div(F["total_murid"], F["total_guru"]), GROUP_B)

    # C. Distribusi
    for k in COUNT_TYPES:
        for j in JENJANG:
            add(f"prop_{k}_{j}", safe_div(F[f"{j}_{k}"], F[f"total_{k}"]), GROUP_C)
    add("jumlah_jenjang_aktif", (base[[f"{j}_sekolah" for j in JENJANG]] > 0).sum(axis=1).astype(float), GROUP_C)

    # D. Ketimpangan rasio antar-jenjang (hanya jenjang dengan rasio valid; butuh >= 2 jenjang)
    R = F[[f"rasio_{j}" for j in JENJANG]]
    n_valid = R.notna().sum(axis=1)
    r_mean, r_std = R.mean(axis=1), R.std(axis=1, ddof=0)
    r_rng = R.max(axis=1) - R.min(axis=1)
    add("rasio_rata2_antarjenjang", r_mean.where(n_valid >= 1), GROUP_D)
    add("rasio_std_antarjenjang", r_std.where(n_valid >= 2), GROUP_D)
    add("rasio_cv_antarjenjang", safe_div(r_std, r_mean).where(n_valid >= 2), GROUP_D)
    add("rasio_selisih_maks_min", r_rng.where(n_valid >= 2), GROUP_D)
    add("ketimpangan_kapasitas_relatif", safe_div(r_rng, r_mean).where(n_valid >= 2), GROUP_D)

    # E. Stabilitas (riwayat <= as_of)
    hist = d.copy()
    hist["tot_murid"] = hist[[f"{j}_murid" for j in JENJANG]].sum(axis=1, min_count=1)
    hist["tot_guru"] = hist[[f"{j}_guru" for j in JENJANG]].sum(axis=1, min_count=1)
    hist["rasio_total"] = safe_div(hist["tot_murid"], hist["tot_guru"])
    stab_rows = {}
    for kec, g in hist.groupby("kecamatan"):
        g = g.sort_values("date")
        r = g["rasio_total"].astype(float)
        month_idx = (g["date"].dt.year * 12 + g["date"].dt.month).to_numpy(float)
        t_years = (month_idx - month_idx.min()) / 12.0
        valid = r.notna().to_numpy()
        slope = np.nan
        if valid.sum() >= 12:
            slope = float(np.polyfit(t_years[valid], r.to_numpy()[valid], 1)[0])
        span = int(month_idx.max() - month_idx.min() + 1)
        gm = gg = np.nan
        if span >= min_history_months_for_growth:
            first, last = g.iloc[:12], g.iloc[-12:]
            fm, lm = first["tot_murid"].mean(), last["tot_murid"].mean()
            fg, lg = first["tot_guru"].mean(), last["tot_guru"].mean()
            gm = (lm / fm - 1.0) * 100 if fm and fm > 0 else np.nan
            gg = (lg / fg - 1.0) * 100 if fg and fg > 0 else np.nan
        mean_r = float(r.mean()) if valid.any() else np.nan
        std_r = float(r.std()) if valid.sum() > 1 else np.nan
        stab_rows[kec] = {
            "rasio_hist_rata2": mean_r,
            "rasio_hist_std": std_r,
            "rasio_hist_cv": std_r / mean_r if mean_r and not np.isnan(std_r) else np.nan,
            "rasio_trend_per_tahun": slope,
            "rasio_rata2_perubahan_absolut": float(r.diff().abs().mean()) if valid.sum() > 1 else np.nan,
            "pertumbuhan_murid_pct": gm,
            "pertumbuhan_guru_pct": gg,
            "rasio_sd_hist_std": float(g["sd_rasio"].std()) if g["sd_rasio"].notna().sum() > 1 else np.nan,
            "rasio_smp_hist_std": float(g["smp_rasio"].std()) if g["smp_rasio"].notna().sum() > 1 else np.nan,
        }
    stab = pd.DataFrame.from_dict(stab_rows, orient="index").reindex(F.index)
    for col in stab.columns:
        add(col, stab[col], GROUP_E)

    F = F.replace([np.inf, -np.inf], np.nan)
    codes = d.groupby("kecamatan")["kode_kecamatan_bps"].first().reindex(F.index)
    meta = {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_months": int(window_months),
        "min_murid_ratio": int(min_murid_ratio),
        "n_bulan_riwayat": int(d["date"].nunique()),
        "kode_kecamatan_bps": {k: int(v) for k, v in codes.items()},
    }
    return F, groups, meta


# --------------------------------------------------------------------------------------
# 4. TRANSFORMER PREPROCESSING KUSTOM
# --------------------------------------------------------------------------------------
class SelectiveLog1p(BaseEstimator, TransformerMixin):
    """log1p pada kolom tertentu (berdasarkan indeks posisi). Dipakai untuk variabel jumlah yang sangat menceng."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        idx = list(self.columns) if self.columns is not None else []
        if idx:
            X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
        return X


class IQRClipper(BaseEstimator, TransformerMixin):
    """Winsorizing berbasis IQR: nilai di luar [Q1 - m*IQR, Q3 + m*IQR] dibatasi (tidak dihapus).

    Jika IQR = 0 pada suatu kolom, kolom itu tidak dipotong agar informasi tidak hilang.
    """

    def __init__(self, multiplier: float = 3.0):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        lower = q1 - self.multiplier * iqr
        upper = q3 + self.multiplier * iqr
        zero = iqr == 0
        lower[zero], upper[zero] = -np.inf, np.inf
        self.lower_, self.upper_ = lower, upper
        self.n_clipped_per_feature_ = ((X < lower) | (X > upper)).sum(axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


COUNT_LIKE_COLUMNS = [f"{j}_{k}" for j in JENJANG for k in COUNT_TYPES] + [f"total_{k}" for k in COUNT_TYPES]


def detect_log_columns(features: pd.DataFrame, skew_threshold: float = 1.0) -> List[str]:
    """Kolom 'jumlah' (non-negatif) dengan skewness > ambang -> kandidat transformasi log1p."""
    out = []
    for c in COUNT_LIKE_COLUMNS:
        if c in features.columns:
            s = features[c].dropna()
            if len(s) > 3 and s.min() >= 0 and abs(s.skew()) > skew_threshold:
                out.append(c)
    return out


def make_preprocessor(columns: Sequence[str], log_columns: Sequence[str] = (), clip_multiplier: float = 3.0,
                      with_scaling: bool = True):
    """Pipeline: imputasi median -> log1p selektif -> IQR clipping -> StandardScaler."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    columns = list(columns)
    idx = [columns.index(c) for c in log_columns if c in columns]
    try:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    except TypeError:  # scikit-learn < 1.2
        imputer = SimpleImputer(strategy="median")
    steps = [("imputer", imputer), ("log1p", SelectiveLog1p(idx)), ("clip", IQRClipper(clip_multiplier))]
    if with_scaling:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


# --------------------------------------------------------------------------------------
# 5. ARTEFAK CLUSTERING
# --------------------------------------------------------------------------------------
def load_cluster_artifacts() -> Dict:
    """Memuat K-Means, pipeline preprocessing, daftar fitur, metadata, dan label cluster."""
    import joblib
    missing = [str(CLUSTER_PATHS[k]) for k in ("kmeans", "preprocessor", "features", "metadata", "labels")
               if not CLUSTER_PATHS[k].exists()]
    if missing:
        raise FileNotFoundError("Artefak clustering belum lengkap (jalankan Notebook 1). Hilang: " + ", ".join(missing))
    return {
        "kmeans": joblib.load(CLUSTER_PATHS["kmeans"]),
        "preprocessor": joblib.load(CLUSTER_PATHS["preprocessor"]),
        "features": load_json(CLUSTER_PATHS["features"])["selected_features"],
        "metadata": load_json(CLUSTER_PATHS["metadata"]),
        "labels": pd.read_csv(CLUSTER_PATHS["labels"]),
    }


def assign_clusters(features_df: pd.DataFrame, artifacts: Dict) -> pd.Series:
    """Memprediksi cluster untuk tabel fitur baru (kolom harus mencakup daftar fitur terpilih)."""
    cols = artifacts["features"]
    absent = [c for c in cols if c not in features_df.columns]
    if absent:
        raise ValueError(f"Kolom fitur clustering tidak ada pada data baru: {absent}")
    X = artifacts["preprocessor"].transform(features_df[cols])
    return pd.Series(artifacts["kmeans"].predict(X), index=features_df.index, name="cluster_id")


def assign_clusters_asof(wide: pd.DataFrame, as_of, artifacts: Dict) -> pd.Series:
    """Cluster per kecamatan memakai HANYA data <= as_of (untuk menghindari kebocoran informasi masa depan)."""
    meta = artifacts["metadata"]
    F, _, _ = build_cluster_features(wide, window_months=meta["window_months"], as_of=as_of,
                                     min_murid_ratio=meta["min_murid_ratio"])
    return assign_clusters(F, artifacts)
