"""EduBalance Surabaya - modul prediktif (dipakai Notebook 2, 3, 4).

Isi modul:
  * pembangunan fitur panel (kecamatan x jenjang x bulan) tanpa kebocoran informasi masa depan;
  * split temporal dengan purging, expanding-window folds;
  * metrik regresi;
  * pembantu XGBoost;
  * PredictionBundle: memuat model + metadata + panel untuk inferensi (tanpa training).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from edu_common import (JENJANG_LABEL, MODELS_PREDICTION, OUT_PREDICTION, PANEL_CSV, load_json, safe_div)

PRED_PATHS = {
    "model_final": MODELS_PREDICTION / "xgb_delta_ratio_final.json",
    "model_eval": MODELS_PREDICTION / "xgb_delta_ratio_eval.json",
    "metadata": MODELS_PREDICTION / "prediction_metadata.json",
    "feature_list": MODELS_PREDICTION / "feature_list.json",
    "preprocessing_config": MODELS_PREDICTION / "preprocessing_config.json",
    "forecast": OUT_PREDICTION / "forecast_latest.csv",
    "backtest": OUT_PREDICTION / "predictions_backtest.csv",
    "eval_overall": OUT_PREDICTION / "evaluation_overall.json",
    "eval_by_kecamatan": OUT_PREDICTION / "evaluation_by_kecamatan.csv",
    "eval_by_jenjang": OUT_PREDICTION / "evaluation_by_jenjang.csv",
    "eval_by_origin": OUT_PREDICTION / "evaluation_by_origin_month.csv",
    "tuning": OUT_PREDICTION / "tuning_results.csv",
    "cluster_experiment": OUT_PREDICTION / "cluster_feature_experiment.json",
    "shap_importance": OUT_PREDICTION / "shap_importance.csv",
    "shap_importance_grouped": OUT_PREDICTION / "shap_importance_grouped.csv",
    "shap_forecast_long": OUT_PREDICTION / "shap_forecast_long.csv",
    "shap_info": OUT_PREDICTION / "shap_info.json",
}

SHAP_DISCLAIMER = (
    "Catatan: nilai SHAP menjelaskan kontribusi fitur terhadap keluaran MODEL (relatif terhadap nilai dasar model), "
    "bukan hubungan sebab-akibat di dunia nyata."
)


# --------------------------------------------------------------------------------------
# FITUR PANEL
# --------------------------------------------------------------------------------------
def build_panel_features(long: pd.DataFrame, horizon: int = 6, lags: Sequence[int] = (1, 2, 3, 6, 12),
                         count_lags: Sequence[int] = (1, 6, 12), roll_windows: Sequence[int] = (3, 6),
                         minmax_window: int = 6, min_valid_obs: int = 24) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    """Membangun fitur + target untuk setiap (kecamatan, jenjang, bulan).

    Semua fitur hanya memakai data pada bulan t dan sebelumnya. Target memakai t+horizon.
    Lag/rolling dihitung per (kecamatan, jenjang) pada kalender bulanan yang lengkap.
    """
    key = ["kecamatan", "jenjang"]
    df = long.copy()
    df["date"] = pd.to_datetime(df["date"])
    n_valid = df.groupby(key)["rasio"].transform("count")
    df = df[n_valid >= min_valid_obs].copy()
    if df.empty:
        raise ValueError("Tidak ada deret (kecamatan x jenjang) yang memenuhi min_valid_obs.")
    df = df.sort_values(key + ["date"]).reset_index(drop=True)

    span = df.groupby(key)["date"].agg(["count", "min", "max"])
    months = (span["max"].dt.year - span["min"].dt.year) * 12 + (span["max"].dt.month - span["min"].dt.month) + 1
    if not (months == span["count"]).all():
        raise ValueError("Kalender bulanan tidak lengkap pada sebagian deret; lag/target berbasis shift tidak valid.")
    if df.duplicated(key + ["date"]).any():
        raise ValueError("Terdapat duplikasi (kecamatan, jenjang, date).")

    g = df.groupby(key, sort=False)
    groups: Dict[str, str] = {}

    def reg(cols: Sequence[str], group: str):
        for c in cols:
            groups[c] = group

    # A. kondisi saat ini
    df["murid_per_sekolah"] = safe_div(df["murid"], df["sekolah"])
    df["guru_per_sekolah"] = safe_div(df["guru"], df["sekolah"])
    df["selisih_murid_guru"] = df["murid"] - df["guru"]
    current = ["murid", "guru", "sekolah", "rasio", "murid_per_sekolah", "guru_per_sekolah", "selisih_murid_guru"]
    reg(current, "kondisi_saat_ini")

    # B. lag
    lag_cols = []
    for L in lags:
        df[f"rasio_lag{L}"] = g["rasio"].shift(L)
        lag_cols.append(f"rasio_lag{L}")
    for L in count_lags:
        df[f"murid_lag{L}"] = g["murid"].shift(L)
        df[f"guru_lag{L}"] = g["guru"].shift(L)
        lag_cols += [f"murid_lag{L}", f"guru_lag{L}"]
    reg(lag_cols, "lag")

    # C. growth
    growth_cols = []
    for L in (1, 3, 6):
        df[f"delta_rasio_{L}"] = df["rasio"] - g["rasio"].shift(L)
        growth_cols.append(f"delta_rasio_{L}")
    for L in (1, 6):
        for col in ("murid", "guru"):
            prev = g[col].shift(L)
            df[f"delta_{col}_{L}"] = df[col] - prev
            df[f"pct_{col}_{L}"] = safe_div(df[f"delta_{col}_{L}"], prev) * 100
            growth_cols += [f"delta_{col}_{L}", f"pct_{col}_{L}"]
    df["delta_sekolah_1"] = df["sekolah"] - g["sekolah"].shift(1)
    growth_cols.append("delta_sekolah_1")
    reg(growth_cols, "growth")

    # D. rolling (jendela berakhir pada bulan t, sehingga hanya memakai informasi yang sudah tersedia)
    roll_cols = []
    for w in roll_windows:
        mp = max(2, w // 2)
        df[f"rasio_roll_mean_{w}"] = g["rasio"].transform(lambda s, w=w, mp=mp: s.rolling(w, min_periods=mp).mean())
        df[f"rasio_roll_std_{w}"] = g["rasio"].transform(lambda s, w=w: s.rolling(w, min_periods=2).std())
        roll_cols += [f"rasio_roll_mean_{w}", f"rasio_roll_std_{w}"]
    mp = max(2, minmax_window // 2)
    df[f"rasio_roll_min_{minmax_window}"] = g["rasio"].transform(lambda s: s.rolling(minmax_window, min_periods=mp).min())
    df[f"rasio_roll_max_{minmax_window}"] = g["rasio"].transform(lambda s: s.rolling(minmax_window, min_periods=mp).max())
    roll_cols += [f"rasio_roll_min_{minmax_window}", f"rasio_roll_max_{minmax_window}"]
    ref_w = max(roll_windows)
    df[f"rasio_minus_roll_mean_{ref_w}"] = df["rasio"] - df[f"rasio_roll_mean_{ref_w}"]
    roll_cols.append(f"rasio_minus_roll_mean_{ref_w}")
    reg(roll_cols, "rolling")

    # E. kalender
    df["kuartal"] = (df["bulan"] - 1) // 3 + 1
    df["semester_akademik"] = np.where(df["bulan"] >= 7, 1, 2)  # 1 = ganjil (Jul-Des), 2 = genap (Jan-Jun)
    df["bulan_target"] = ((df["bulan"] - 1 + horizon) % 12) + 1
    cal_cols = ["bulan", "tahun", "kuartal", "semester_akademik", "bulan_target"]
    reg(cal_cols, "kalender")

    # Target (hanya untuk pelatihan/evaluasi; TIDAK menjadi fitur)
    g = df.groupby(key, sort=False)
    df["_imp"] = df["is_imputed"].astype(int)
    df["target_date"] = df["date"] + pd.DateOffset(months=horizon)
    df["rasio_target"] = g["rasio"].shift(-horizon)
    df["target_imputed"] = g["_imp"].shift(-horizon)
    df["delta_target"] = df["rasio_target"] - df["rasio"]
    df["label_valid"] = (df["rasio_target"].notna() & (df["target_imputed"] == 0)
                         & df["rasio"].notna() & ~df["is_imputed"].astype(bool))
    df = df.drop(columns=["_imp"])

    numeric_cols = current + lag_cols + growth_cols + roll_cols + cal_cols
    for c in numeric_cols:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df, numeric_cols, groups


def _safe_token(x) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(x)).strip("_")


def categorical_levels(df: pd.DataFrame, cols: Sequence[str]) -> Dict[str, List[str]]:
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in cols}


def make_design_matrix(df: pd.DataFrame, numeric_cols: Sequence[str], cat_levels: Dict[str, List[str]]) -> pd.DataFrame:
    """Matriks fitur: numerik + one-hot kategorikal dengan level tetap (konsisten antara training dan inferensi)."""
    X = df[list(numeric_cols)].astype(float).copy()
    new = {}
    for col, levels in cat_levels.items():
        vals = df[col].astype(str)
        for lv in levels:
            new[f"{col}__{_safe_token(lv)}"] = (vals == str(lv)).astype(float)
    if new:
        X = pd.concat([X, pd.DataFrame(new, index=df.index)], axis=1)
    return X


# --------------------------------------------------------------------------------------
# SPLIT TEMPORAL
# --------------------------------------------------------------------------------------
def temporal_split(origin_dates, horizon: int = 6, val_dates_n: int = 6, test_dates_n: int = 6,
                   min_train_dates: int = 12) -> Dict[str, List[pd.Timestamp]]:
    """Split temporal berdasarkan bulan asal (origin) dengan purging.

    Baris latih/validasi hanya boleh memiliki tanggal target <= origin pertama pada split berikutnya,
    sehingga tidak ada target yang 'bocor' ke periode yang dievaluasi.
    """
    dates = sorted(pd.to_datetime(pd.Series(list(origin_dates))).unique())
    dates = [pd.Timestamp(d) for d in dates]
    if len(dates) < val_dates_n + test_dates_n + min_train_dates:
        raise ValueError(f"Jumlah bulan berlabel ({len(dates)}) terlalu sedikit untuk skema split yang diminta. "
                         "Kurangi val/test atau min_train_dates di konfigurasi.")
    test = dates[-test_dates_n:]
    cut_val = test[0] - pd.DateOffset(months=horizon)
    val_pool = [d for d in dates if d <= cut_val]
    val = val_pool[-val_dates_n:]
    if len(val) < val_dates_n:
        raise ValueError("Bulan validasi tidak cukup setelah purging.")
    cut_train = val[0] - pd.DateOffset(months=horizon)
    train = [d for d in dates if d <= cut_train]
    if len(train) < min_train_dates:
        raise ValueError(f"Bulan latih setelah purging ({len(train)}) kurang dari min_train_dates={min_train_dates}.")
    return {"train": train, "val": val, "test": test}


def expanding_window_folds(pool_dates, n_folds: int = 4, block: int = 4, horizon: int = 6,
                           min_train_dates: int = 12) -> List[Dict[str, List[pd.Timestamp]]]:
    """Fold validasi expanding-window dengan purging; hanya memakai tanggal pada pool (tanpa data uji)."""
    dates = sorted(pd.Timestamp(d) for d in pd.Series(list(pool_dates)).unique())
    folds = []
    for i in range(n_folds, 0, -1):
        end = len(dates) - (i - 1) * block
        start = end - block
        if start <= 0:
            continue
        val = dates[start:end]
        cut = val[0] - pd.DateOffset(months=horizon)
        train = [d for d in dates if d <= cut]
        if len(train) >= min_train_dates and val:
            folds.append({"train": train, "val": val})
    return folds


# --------------------------------------------------------------------------------------
# METRIK
# --------------------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    n = int(len(y))
    if n == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "sMAPE_pct": np.nan}
    err = y - p
    denom = np.abs(y) + np.abs(p)
    smape = float(np.mean(np.where(denom == 0, 0.0, 2 * np.abs(err) / np.where(denom == 0, 1.0, denom))) * 100)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / ss_tot) if n > 1 and ss_tot > 0 else np.nan
    return {"n": n, "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": r2, "sMAPE_pct": smape}


def metrics_by_group(df: pd.DataFrame, group_cols: Sequence[str], actual: str, pred: str, baseline: str) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(list(group_cols)):
        k = k if isinstance(k, tuple) else (k,)
        mm = regression_metrics(g[actual], g[pred])
        mb = regression_metrics(g[actual], g[baseline])
        row = dict(zip(group_cols, k))
        row.update({"n": mm["n"], "MAE_model": mm["MAE"], "RMSE_model": mm["RMSE"], "sMAPE_model_pct": mm["sMAPE_pct"],
                    "MAE_baseline": mb["MAE"], "RMSE_baseline": mb["RMSE"], "sMAPE_baseline_pct": mb["sMAPE_pct"]})
        row["selisih_MAE(model-baseline)"] = mm["MAE"] - mb["MAE"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# XGBOOST
# --------------------------------------------------------------------------------------
def make_xgb(params: Dict, n_estimators: int, early_stopping_rounds: Optional[int] = None,
             random_state: int = 42, objective: str = "reg:squarederror", eval_metric: str = "mae"):
    """Membuat XGBRegressor. early_stopping_rounds memerlukan xgboost >= 1.6 (diisi lewat konstruktor)."""
    from xgboost import XGBRegressor
    p = {"objective": objective, "tree_method": "hist", "n_jobs": -1, "random_state": random_state,
         "n_estimators": int(n_estimators), "eval_metric": eval_metric}
    p.update({k: v for k, v in params.items() if k != "n_estimators"})
    if early_stopping_rounds:
        p["early_stopping_rounds"] = int(early_stopping_rounds)
    return XGBRegressor(**p)


# --------------------------------------------------------------------------------------
# LABEL FITUR (untuk penjelasan berbahasa Indonesia)
# --------------------------------------------------------------------------------------
_STATIC_LABELS = {
    "murid": "jumlah murid saat ini", "guru": "jumlah guru saat ini", "sekolah": "jumlah sekolah saat ini",
    "rasio": "rasio murid-guru saat ini", "murid_per_sekolah": "murid per sekolah",
    "guru_per_sekolah": "guru per sekolah", "selisih_murid_guru": "selisih jumlah murid dan guru",
    "bulan": "bulan asal prediksi", "tahun": "tahun asal prediksi", "kuartal": "kuartal asal prediksi",
    "semester_akademik": "semester akademik asal prediksi", "bulan_target": "bulan yang diprediksi",
    "delta_sekolah_1": "perubahan jumlah sekolah 1 bulan",
}


def describe_feature(name: str) -> str:
    """Deskripsi singkat berbahasa Indonesia untuk nama fitur."""
    if "__" in name:
        col, val = name.split("__", 1)
        if col == "jenjang":
            return f"jenjang = {JENJANG_LABEL.get(val.lower(), val)}"
        if col in ("cluster", "cluster_id"):
            return f"anggota cluster {val}"
        return f"{col} = {val.replace('_', ' ')}"
    if name in _STATIC_LABELS:
        return _STATIC_LABELS[name]
    patterns = [
        (r"^rasio_lag(\d+)$", "rasio murid-guru {0} bulan sebelumnya"),
        (r"^murid_lag(\d+)$", "jumlah murid {0} bulan sebelumnya"),
        (r"^guru_lag(\d+)$", "jumlah guru {0} bulan sebelumnya"),
        (r"^delta_rasio_(\d+)$", "perubahan rasio dibanding {0} bulan sebelumnya"),
        (r"^delta_murid_(\d+)$", "perubahan jumlah murid dibanding {0} bulan sebelumnya"),
        (r"^delta_guru_(\d+)$", "perubahan jumlah guru dibanding {0} bulan sebelumnya"),
        (r"^pct_murid_(\d+)$", "persentase pertumbuhan murid {0} bulan"),
        (r"^pct_guru_(\d+)$", "persentase pertumbuhan guru {0} bulan"),
        (r"^rasio_roll_mean_(\d+)$", "rata-rata rasio {0} bulan terakhir"),
        (r"^rasio_roll_std_(\d+)$", "variasi (simpangan baku) rasio {0} bulan terakhir"),
        (r"^rasio_roll_min_(\d+)$", "rasio terendah {0} bulan terakhir"),
        (r"^rasio_roll_max_(\d+)$", "rasio tertinggi {0} bulan terakhir"),
        (r"^rasio_minus_roll_mean_(\d+)$", "selisih rasio saat ini terhadap rata-rata {0} bulan"),
    ]
    for pat, tpl in patterns:
        m = re.match(pat, name)
        if m:
            return tpl.format(*m.groups())
    return name.replace("_", " ")


# --------------------------------------------------------------------------------------
# INFERENSI
# --------------------------------------------------------------------------------------
class PredictionBundle:
    """Memuat model XGBoost + metadata + panel fitur. Hanya inferensi, tidak ada training."""

    def __init__(self, model, meta: Dict, panel: pd.DataFrame):
        self.model = model
        self.meta = meta
        self.panel = panel
        self._forecast: Optional[pd.DataFrame] = None

    @classmethod
    def load(cls, model_key: str = "model_final") -> "PredictionBundle":
        missing = [str(PRED_PATHS[k]) for k in (model_key, "metadata") if not PRED_PATHS[k].exists()]
        if not PANEL_CSV.exists():
            missing.append(str(PANEL_CSV))
        if missing:
            raise FileNotFoundError("Artefak prediktif belum lengkap (jalankan Notebook 2). Hilang: " + ", ".join(missing))
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(str(PRED_PATHS[model_key]))
        meta = load_json(PRED_PATHS["metadata"])
        panel = pd.read_csv(PANEL_CSV, parse_dates=["date", "target_date"])
        if "cluster_id" in panel.columns:
            panel["cluster_id"] = panel["cluster_id"].map(lambda v: str(int(v)) if pd.notna(v) else np.nan)
        return cls(model, meta, panel)

    def design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = make_design_matrix(df, self.meta["numeric_features"], self.meta["categorical_levels"])
        return X.reindex(columns=self.meta["feature_columns"], fill_value=0.0)

    def forecast_latest(self) -> pd.DataFrame:
        """Prediksi rasio t+horizon untuk bulan terakhir data (dihitung langsung oleh model tersimpan)."""
        if self._forecast is not None:
            return self._forecast.copy()
        last = self.panel["date"].max()
        rows = self.panel[(self.panel["date"] == last) & self.panel["rasio"].notna()].copy()
        if rows.empty:
            raise ValueError("Tidak ada baris valid pada bulan terakhir untuk diprediksi.")
        X = self.design(rows)
        delta = self.model.predict(X)
        out = rows[["kecamatan", "jenjang", "date", "target_date", "rasio"]].copy()
        out = out.rename(columns={"date": "origin_date", "rasio": "rasio_saat_ini"})
        out["prediksi_delta"] = delta
        out["prediksi_rasio"] = out["rasio_saat_ini"] + out["prediksi_delta"]
        out["jenjang_label"] = out["jenjang"].map(JENJANG_LABEL)
        out["horizon_bulan"] = int(self.meta["horizon_months"])
        self._forecast = out.sort_values(["jenjang", "kecamatan"]).reset_index(drop=True)
        return self._forecast.copy()


def explain_from_shap_long(shap_long: pd.DataFrame, kecamatan: str, jenjang: str, top_n: int = 6) -> Dict:
    """Ringkasan kontribusi fitur (SHAP) untuk satu prediksi, dari tabel SHAP tersimpan."""
    sub = shap_long[(shap_long["kecamatan"] == kecamatan) & (shap_long["jenjang"] == jenjang)]
    if sub.empty:
        raise KeyError(f"Tidak ada hasil SHAP untuk {kecamatan} / {jenjang}.")
    sub = sub.assign(abs_shap=sub["shap_value"].abs())
    top = sub.sort_values("abs_shap", ascending=False).head(top_n)
    return {
        "kecamatan": kecamatan, "jenjang": jenjang,
        "nilai_dasar_model_delta": float(sub["base_value"].iloc[0]),
        "total_kontribusi_shap_delta": float(sub["shap_value"].sum()),
        "faktor_teratas": [
            {"fitur": r.feature, "deskripsi": describe_feature(r.feature), "nilai_fitur": r.feature_value,
             "kontribusi_shap_delta": float(r.shap_value),
             "arah": "menaikkan prediksi perubahan rasio" if r.shap_value > 0 else "menurunkan prediksi perubahan rasio"}
            for r in top.itertuples()
        ],
        "catatan": SHAP_DISCLAIMER,
    }


def format_explanation(ex: Dict) -> str:
    """Mengubah hasil explain_from_shap_long menjadi teks ringkas berbahasa Indonesia."""
    lines = [f"Faktor yang paling berkontribusi pada prediksi perubahan rasio ({ex['kecamatan']}, "
             f"{JENJANG_LABEL.get(ex['jenjang'], ex['jenjang'])}); nilai dasar model = {ex['nilai_dasar_model_delta']:+.3f}, "
             f"total kontribusi fitur = {ex['total_kontribusi_shap_delta']:+.3f}:"]
    for f in ex["faktor_teratas"]:
        val = f["nilai_fitur"]
        val_txt = f"{val:.3f}" if isinstance(val, (int, float, np.floating)) and not pd.isna(val) else "tidak tersedia"
        lines.append(f"- {f['deskripsi']} (nilai {val_txt}): {f['kontribusi_shap_delta']:+.3f} -> {f['arah']}")
    lines.append(ex["catatan"])
    return "\n".join(lines)
