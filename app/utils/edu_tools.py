"""EduBalance Surabaya - tools analisis yang dapat dipanggil LLM.

Semua tool membaca artefak/dataset nyata (hasil Notebook 1 dan 2). Tidak ada nilai fiktif.
Setiap hasil memuat `kategori` agar fakta, prediksi, interpretasi, dan rekomendasi tidak tercampur:
  fakta_dataset | prediksi_model | interpretasi_model | info_cluster | rekomendasi_bahan | knowledge_base
"""
from __future__ import annotations

import difflib
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import edu_common as ec
import edu_panel as ep
from edu_common import JENJANG, JENJANG_LABEL, normalize_name


class ToolError(ValueError):
    pass


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(float(obj), 3)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NaT or obj is pd.NA:
        return None
    return obj


JENJANG_ALIAS = {"sd": "sd", "smp": "smp", "mi": "mi", "mts": "mts", "madrasah ibtidaiyah": "mi",
                 "madrasah tsanawiyah": "mts", "sekolah dasar": "sd", "sekolah menengah pertama": "smp"}

_J = {"type": "string", "enum": JENJANG, "description": "Jenjang: sd, smp, mi, atau mts."}
_K = {"type": "string", "description": "Nama kecamatan di Surabaya (mis. 'Wonokromo')."}

TOOL_DEFINITIONS: List[Dict] = [
    {"name": "list_kecamatan", "description": "Daftar seluruh kecamatan yang tersedia di dataset.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_cluster_info", "description": "Cluster (hasil K-Means) suatu kecamatan, nama cluster, dan nilai fitur kecamatan dibanding rata-rata cluster.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K}, "required": ["kecamatan"]}},
    {"name": "get_cluster_profile", "description": "Profil karakteristik suatu cluster: anggota, rata-rata/median fitur, narasi karakteristik.",
     "parameters": {"type": "object", "properties": {"cluster_id": {"type": "integer"}}, "required": ["cluster_id"]}},
    {"name": "list_districts_in_cluster", "description": "Daftar kecamatan pada cluster tertentu. Tanpa cluster_id: ringkasan semua cluster.",
     "parameters": {"type": "object", "properties": {"cluster_id": {"type": "integer"}}}},
    {"name": "get_current_ratio", "description": "Kondisi terbaru (bulan data terakhir): jumlah sekolah, murid, guru, dan rasio murid-guru. Tanpa jenjang: semua jenjang.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J}, "required": ["kecamatan"]}},
    {"name": "get_ratio_history", "description": "Riwayat rasio murid-guru bulanan suatu kecamatan dan jenjang.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J, "last_n_months": {"type": "integer", "minimum": 3, "maximum": 60}},
                    "required": ["kecamatan", "jenjang"]}},
    {"name": "get_forecast", "description": "Prediksi XGBoost rasio murid-guru enam bulan ke depan (dihitung oleh model tersimpan). Tanpa jenjang: semua jenjang.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J}, "required": ["kecamatan"]}},
    {"name": "compare_current_vs_forecast", "description": "Membandingkan rasio saat ini dengan prediksi, termasuk posisi relatif terhadap kecamatan lain pada jenjang yang sama.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J}, "required": ["kecamatan"]}},
    {"name": "explain_forecast", "description": "Faktor (SHAP) yang berkontribusi pada prediksi suatu kecamatan dan jenjang. Bukan sebab-akibat.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J, "top_n": {"type": "integer", "minimum": 1, "maximum": 12}},
                    "required": ["kecamatan", "jenjang"]}},
    {"name": "get_model_performance", "description": "Hasil evaluasi model prediksi pada data uji, termasuk perbandingan dengan baseline persistence.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "rank_districts_by_ratio", "description": "Mengurutkan kecamatan berdasarkan rasio murid-guru saat ini atau hasil prediksi pada satu jenjang.",
     "parameters": {"type": "object", "properties": {"jenjang": _J, "basis": {"type": "string", "enum": ["saat_ini", "prediksi"]},
                                                      "urutan": {"type": "string", "enum": ["tertinggi", "terendah"]}, "top_n": {"type": "integer", "minimum": 1, "maximum": 31}},
                    "required": ["jenjang"]}},
    {"name": "identify_attention_districts", "description": "Kecamatan yang relatif perlu diperhatikan berdasarkan aturan transparan (rasio tinggi, kenaikan prediksi besar) relatif antar-kecamatan. Bukan standar resmi.",
     "parameters": {"type": "object", "properties": {"jenjang": _J, "top_n": {"type": "integer", "minimum": 1, "maximum": 20},
                                                      "percentile": {"type": "integer", "minimum": 50, "maximum": 95}}}},
    {"name": "find_large_ratio_changes", "description": "Kecamatan dengan perubahan rasio terbesar: prediksi (6 bulan ke depan) atau historis (12 bulan terakhir).",
     "parameters": {"type": "object", "properties": {"jenjang": _J, "basis": {"type": "string", "enum": ["prediksi", "historis"]},
                                                      "top_n": {"type": "integer", "minimum": 1, "maximum": 20}}}},
    {"name": "combine_cluster_and_forecast", "description": "Menggabungkan cluster dan prediksi: ringkasan rata-rata rasio saat ini/prediksi per cluster dan jenjang.",
     "parameters": {"type": "object", "properties": {"cluster_id": {"type": "integer"}}}},
    {"name": "summarize_education_condition", "description": "Ringkasan kondisi pendidikan (fakta terbaru) untuk seluruh kota atau satu kecamatan, plus cluster dan prediksi bila ada.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K}}},
    {"name": "get_recommendation_evidence", "description": "Mengumpulkan bukti terstruktur (fakta, cluster, prediksi, faktor SHAP, indikator perhatian) sebagai bahan rekomendasi. Rekomendasi disusun oleh asisten dan harus diberi label bukan keputusan resmi.",
     "parameters": {"type": "object", "properties": {"kecamatan": _K, "jenjang": _J}, "required": ["kecamatan"]}},
    {"name": "search_knowledge_base", "description": "Mencari dokumen knowledge base (metodologi, definisi, dokumen kebijakan yang diunggah). Gunakan untuk pertanyaan definisi/metodologi/kebijakan.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 8}},
                    "required": ["query"]}},
]


class EduTools:
    """Kumpulan tool. `EduTools.load()` memuat artefak; bagian yang belum ada ditandai dan tool terkait memberi pesan jelas."""

    def __init__(self, rag=None):
        self.rag = rag
        self.problems: List[str] = []
        self.long = self.labels = self.features_table = self.profile = self.narratives = None
        self.cluster_meta = self.forecast = self.shap_long = self.eval_overall = self.pred_meta = None
        self.selected_features: List[str] = []
        self._load()
        self._dispatch: Dict[str, Callable] = {t["name"]: getattr(self, t["name"]) for t in TOOL_DEFINITIONS}
        self.kecamatan_list = sorted(self.long["kecamatan"].unique().tolist())

    @classmethod
    def load(cls, rag=None) -> "EduTools":
        return cls(rag)

    # ---------------------------------------------------------------- loading
    def _load(self):
        wide = ec.load_clean_wide()
        self.long = ec.to_long(wide)
        self.last_date = self.long["date"].max()
        try:
            art = ec.load_cluster_artifacts()
            self.labels = art["labels"]
            self.selected_features = art["features"]
            self.cluster_meta = art["metadata"]
            self.features_table = pd.read_csv(ec.CLUSTER_PATHS["features_table"])
            self.profile = pd.read_csv(ec.CLUSTER_PATHS["profile"])
            self.narratives = ec.load_json(ec.CLUSTER_PATHS["narratives"]) if ec.CLUSTER_PATHS["narratives"].exists() else []
        except FileNotFoundError as e:
            self.problems.append(f"clustering: {e}")
        try:
            self.bundle = ep.PredictionBundle.load("model_final")
            self.pred_meta = self.bundle.meta
            self.forecast = self.bundle.forecast_latest()
            if self.labels is not None:
                self.forecast = self.forecast.merge(self.labels[["kecamatan", "cluster_id"]], on="kecamatan", how="left")
            if ep.PRED_PATHS["shap_forecast_long"].exists():
                self.shap_long = pd.read_csv(ep.PRED_PATHS["shap_forecast_long"])
            if ep.PRED_PATHS["eval_overall"].exists():
                self.eval_overall = ec.load_json(ep.PRED_PATHS["eval_overall"])
        except FileNotFoundError as e:
            self.problems.append(f"prediksi: {e}")

    # ---------------------------------------------------------------- helpers
    def resolve_kecamatan(self, name: str) -> str:
        if not name or not str(name).strip():
            raise ToolError("Nama kecamatan kosong.")
        norm = normalize_name(name)
        lookup = {normalize_name(k): k for k in self.kecamatan_list}
        if norm in lookup:
            return lookup[norm]
        match = difflib.get_close_matches(norm, list(lookup), n=3, cutoff=0.7)
        if len(match) == 1 or (match and difflib.SequenceMatcher(None, norm, match[0]).ratio() > 0.85):
            return lookup[match[0]]
        sugg = [lookup[m] for m in match] or self.kecamatan_list[:5]
        raise ToolError(f"Kecamatan '{name}' tidak ditemukan. Kemungkinan: {sugg}")

    @staticmethod
    def resolve_jenjang(j: Optional[str]) -> Optional[str]:
        if j is None or str(j).strip() == "":
            return None
        key = str(j).strip().lower()
        if key in JENJANG_ALIAS:
            return JENJANG_ALIAS[key]
        raise ToolError(f"Jenjang '{j}' tidak dikenal. Pilihan: {JENJANG}")

    def _need(self, attr: str, label: str):
        if getattr(self, attr) is None:
            raise ToolError(f"Artefak {label} belum tersedia. Jalankan notebook terkait. Detail: {self.problems}")

    def _snapshot(self) -> pd.DataFrame:
        return self.long[self.long["date"] == self.last_date]

    def _wrap(self, kategori, data, sumber, catatan=None):
        out = {"kategori": kategori, "sumber": sumber, "data": data}
        if catatan:
            out["catatan"] = catatan
        return _clean(out)

    # ---------------------------------------------------------------- dispatcher
    def call(self, name: str, arguments: Optional[Dict] = None) -> Dict:
        arguments = arguments or {}
        if name not in self._dispatch:
            return {"error": f"Tool '{name}' tidak dikenal.", "tools_tersedia": list(self._dispatch)}
        spec = next(t for t in TOOL_DEFINITIONS if t["name"] == name)
        missing = [r for r in spec["parameters"].get("required", []) if arguments.get(r) in (None, "")]
        if missing:
            return {"error": f"Argumen wajib hilang: {missing}"}
        allowed = set(spec["parameters"].get("properties", {}))
        args = {k: v for k, v in arguments.items() if k in allowed}
        try:
            return self._dispatch[name](**args)
        except ToolError as e:
            return {"error": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"error": f"Kesalahan internal tool {name}: {type(e).__name__}: {e}"}

    # ---------------------------------------------------------------- A. clustering
    def list_kecamatan(self):
        return self._wrap("fakta_dataset", {"kecamatan": self.kecamatan_list, "jumlah": len(self.kecamatan_list)}, "dataset bersih")

    def get_cluster_info(self, kecamatan):
        self._need("labels", "clustering")
        kec = self.resolve_kecamatan(kecamatan)
        row = self.labels[self.labels["kecamatan"] == kec]
        if row.empty:
            raise ToolError(f"{kec} tidak ada pada label cluster.")
        cid = int(row["cluster_id"].iloc[0])
        ft = self.features_table.set_index("kecamatan")
        prof = self.profile[(self.profile["cluster_id"] == cid) & (self.profile["dipakai_clustering"])].set_index("fitur")
        feats = {f: {"nilai_kecamatan": ft.loc[kec, f], "rata2_cluster": prof.loc[f, "mean"], "rata2_kota": ft[f].mean(),
                     "z_cluster_vs_kota": prof.loc[f, "z_mean_vs_kota"]} for f in self.selected_features if f in ft.columns and f in prof.index}
        data = {"kecamatan": kec, "cluster_id": cid, "nama_cluster": row["cluster_name"].iloc[0], "fitur_terpilih": feats,
                "jendela_data": {"awal": self.cluster_meta["window_start"], "akhir": self.cluster_meta["as_of"]}}
        return self._wrap("info_cluster", data, "outputs/clustering (K-Means)",
                          "Cluster bersifat deskriptif atas fitur terpilih; bukan penilaian mutu pendidikan.")

    def get_cluster_profile(self, cluster_id):
        self._need("labels", "clustering")
        cid = int(cluster_id)
        if cid not in set(self.labels["cluster_id"]):
            raise ToolError(f"cluster_id {cid} tidak ada. Tersedia: {sorted(self.labels['cluster_id'].unique().tolist())}")
        members = self.labels[self.labels["cluster_id"] == cid]["kecamatan"].tolist()
        p = self.profile[(self.profile["cluster_id"] == cid) & (self.profile["dipakai_clustering"])]
        stats = {r.fitur: {"mean": r.mean, "median": r.median, "z_vs_kota": r.z_mean_vs_kota} for r in p.itertuples()}
        nar = next((n for n in (self.narratives or []) if n["cluster_id"] == cid), None)
        return self._wrap("info_cluster", {"cluster_id": cid, "nama_cluster": p["cluster_name"].iloc[0], "n_kecamatan": len(members),
                                           "anggota": members, "statistik_fitur_terpilih": stats, "narasi_otomatis": nar},
                          "outputs/clustering")

    def list_districts_in_cluster(self, cluster_id=None):
        self._need("labels", "clustering")
        if cluster_id is None:
            g = self.labels.groupby(["cluster_id", "cluster_name"])["kecamatan"].apply(list).reset_index()
            return self._wrap("info_cluster", g.to_dict("records"), "outputs/clustering")
        cid = int(cluster_id)
        sub = self.labels[self.labels["cluster_id"] == cid]
        if sub.empty:
            raise ToolError(f"cluster_id {cid} tidak ada.")
        return self._wrap("info_cluster", {"cluster_id": cid, "nama_cluster": sub["cluster_name"].iloc[0], "kecamatan": sub["kecamatan"].tolist()},
                          "outputs/clustering")

    # ---------------------------------------------------------------- B. predictive
    def get_current_ratio(self, kecamatan, jenjang=None):
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        s = self._snapshot()
        s = s[(s["kecamatan"] == kec) & ((s["jenjang"] == j) if j else True)]
        rows = [{"jenjang": JENJANG_LABEL[r.jenjang], "sekolah": r.sekolah, "murid": r.murid, "guru": r.guru,
                 "rasio_murid_per_guru": r.rasio, "status_rasio": "valid" if r.jenjang_aktif else "tidak_tersedia_atau_tidak_valid"}
                for r in s.itertuples()]
        return self._wrap("fakta_dataset", {"kecamatan": kec, "bulan_data": self.last_date, "jenjang": rows},
                          "dataset bersih (rasio dihitung ulang = murid/guru)",
                          "Rasio 'tidak tersedia' berarti jenjang tidak ada di kecamatan tersebut atau jumlahnya terlalu kecil untuk rasio yang stabil.")

    def get_ratio_history(self, kecamatan, jenjang, last_n_months=24):
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        n = int(last_n_months or 24)
        h = self.long[(self.long["kecamatan"] == kec) & (self.long["jenjang"] == j)].sort_values("date").tail(n)
        if h["rasio"].notna().sum() == 0:
            raise ToolError(f"Tidak ada rasio valid untuk {kec} / {JENJANG_LABEL[j]} (jenjang mungkin tidak tersedia).")
        data = {"kecamatan": kec, "jenjang": JENJANG_LABEL[j],
                "riwayat": [{"bulan": r.date.strftime("%Y-%m"), "rasio": r.rasio, "murid": r.murid, "guru": r.guru, "diimputasi": bool(r.is_imputed)}
                            for r in h.itertuples()],
                "ringkasan": {"min": h["rasio"].min(), "maks": h["rasio"].max(), "rata2": h["rasio"].mean(),
                              "perubahan_awal_ke_akhir": h["rasio"].dropna().iloc[-1] - h["rasio"].dropna().iloc[0]}}
        return self._wrap("fakta_dataset", data, "dataset bersih")

    def _fc(self, kec, j=None):
        self._need("forecast", "prediksi")
        f = self.forecast[self.forecast["kecamatan"] == kec]
        if j:
            f = f[f["jenjang"] == j]
        if f.empty:
            raise ToolError("Tidak ada prediksi untuk kombinasi tersebut (jenjang tidak tersedia/rasio tidak valid pada bulan terakhir).")
        return f

    def get_forecast(self, kecamatan, jenjang=None):
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        f = self._fc(kec, j)
        rows = [{"jenjang": JENJANG_LABEL[r.jenjang], "bulan_asal": r.origin_date, "bulan_target": r.target_date,
                 "rasio_saat_ini": r.rasio_saat_ini, "prediksi_perubahan": r.prediksi_delta, "prediksi_rasio": r.prediksi_rasio}
                for r in f.itertuples()]
        return self._wrap("prediksi_model", {"kecamatan": kec, "prediksi": rows}, "model XGBoost tersimpan (delta rasio 6 bulan)",
                          "Ini hasil prediksi model, bukan fakta dan bukan proyeksi resmi. Lihat get_model_performance untuk tingkat kesalahan.")

    def compare_current_vs_forecast(self, kecamatan, jenjang=None):
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        f = self._fc(kec, j)
        rows = []
        for r in f.itertuples():
            same = self.forecast[self.forecast["jenjang"] == r.jenjang]
            rows.append({"jenjang": JENJANG_LABEL[r.jenjang], "rasio_saat_ini": r.rasio_saat_ini, "prediksi_rasio": r.prediksi_rasio,
                         "selisih": r.prediksi_delta, "selisih_persen": r.prediksi_delta / r.rasio_saat_ini * 100,
                         "arah": "naik" if r.prediksi_delta > 0 else "turun" if r.prediksi_delta < 0 else "tetap",
                         "persentil_rasio_saat_ini_antar_kecamatan": float((same["rasio_saat_ini"] <= r.rasio_saat_ini).mean() * 100),
                         "persentil_rasio_prediksi_antar_kecamatan": float((same["prediksi_rasio"] <= r.prediksi_rasio).mean() * 100),
                         "n_kecamatan_pembanding": int(len(same))})
        return self._wrap("prediksi_model", {"kecamatan": kec, "perbandingan": rows}, "dataset (saat ini) dan model XGBoost (prediksi)")

    def explain_forecast(self, kecamatan, jenjang, top_n=6):
        self._need("shap_long", "SHAP")
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        if j is None:
            raise ToolError("Jenjang wajib diisi.")
        try:
            ex = ep.explain_from_shap_long(self.shap_long, kec, j, int(top_n or 6))
        except KeyError as e:
            raise ToolError(str(e))
        return self._wrap("interpretasi_model", ex, "SHAP atas model XGBoost", ep.SHAP_DISCLAIMER)

    def get_model_performance(self):
        self._need("eval_overall", "evaluasi model")
        test = [r for r in self.eval_overall["ringkasan"] if r["split"] == "test"]
        return self._wrap("prediksi_model", {"evaluasi_data_uji": test, "baseline": self.eval_overall["baseline"],
                                             "kesimpulan_otomatis": self.eval_overall["verdict_otomatis"],
                                             "periode_split": self.pred_meta["periode_split"]}, "outputs/prediction/evaluation_overall.json")

    # ---------------------------------------------------------------- C. analisis
    def _snap_rasio(self, j):
        s = self._snapshot()
        s = s[(s["jenjang"] == j) & s["rasio"].notna()]
        return s[["kecamatan", "rasio", "murid", "guru", "sekolah"]]

    def rank_districts_by_ratio(self, jenjang, basis="saat_ini", urutan="tertinggi", top_n=10):
        j = self.resolve_jenjang(jenjang)
        top_n = int(top_n or 10)
        if basis == "prediksi":
            self._need("forecast", "prediksi")
            d = self.forecast[self.forecast["jenjang"] == j][["kecamatan", "rasio_saat_ini", "prediksi_rasio"]].rename(columns={"prediksi_rasio": "nilai"})
            kategori, sumber = "prediksi_model", "model XGBoost"
        else:
            d = self._snap_rasio(j).rename(columns={"rasio": "nilai"})[["kecamatan", "nilai"]]
            kategori, sumber = "fakta_dataset", "dataset bersih"
        d = d.sort_values("nilai", ascending=(urutan == "terendah")).head(top_n)
        d.insert(0, "peringkat", range(1, len(d) + 1))
        return self._wrap(kategori, {"jenjang": JENJANG_LABEL[j], "basis": basis, "urutan": urutan, "peringkat": d.to_dict("records")}, sumber)

    def identify_attention_districts(self, jenjang=None, top_n=5, percentile=75):
        self._need("forecast", "prediksi")
        j = self.resolve_jenjang(jenjang)
        pct = float(percentile or 75)
        rows = []
        for jj in ([j] if j else JENJANG):
            f = self.forecast[self.forecast["jenjang"] == jj]
            if len(f) < 4:
                continue
            thr_r, thr_d = np.percentile(f["prediksi_rasio"], pct), np.percentile(f["prediksi_delta"], pct)
            for r in f.itertuples():
                flags = []
                if r.prediksi_rasio >= thr_r:
                    flags.append(f"rasio prediksi termasuk {100 - pct:.0f}% tertinggi antar-kecamatan ({JENJANG_LABEL[jj]})")
                if r.prediksi_delta >= thr_d and r.prediksi_delta > 0:
                    flags.append(f"kenaikan rasio prediksi termasuk {100 - pct:.0f}% terbesar")
                if flags:
                    rows.append({"kecamatan": r.kecamatan, "jenjang": JENJANG_LABEL[jj], "rasio_saat_ini": r.rasio_saat_ini,
                                 "prediksi_rasio": r.prediksi_rasio, "prediksi_perubahan": r.prediksi_delta,
                                 "cluster_id": getattr(r, "cluster_id", None), "jumlah_indikator": len(flags), "indikator": flags})
        rows.sort(key=lambda x: (-x["jumlah_indikator"], -x["prediksi_rasio"]))
        return self._wrap("rekomendasi_bahan", {"aturan": f"Relatif antar-kecamatan pada jenjang yang sama (persentil {pct:.0f}); bukan standar kebijakan/ambang resmi.",
                                                "daftar": rows[:int(top_n or 5)], "total_memenuhi_aturan": len(rows)},
                          "model XGBoost + dataset", "Daftar ini sinyal analitis relatif, bukan penilaian resmi.")

    def find_large_ratio_changes(self, jenjang=None, basis="prediksi", top_n=5):
        j = self.resolve_jenjang(jenjang)
        top_n = int(top_n or 5)
        if basis == "historis":
            piv = self.long.pivot_table(index="kecamatan", columns=["jenjang", "date"], values="rasio")
            rows = []
            prev_date = self.last_date - pd.DateOffset(months=12)
            for jj in ([j] if j else JENJANG):
                if (jj, self.last_date) not in piv.columns or (jj, prev_date) not in piv.columns:
                    continue
                d = (piv[(jj, self.last_date)] - piv[(jj, prev_date)]).dropna()
                for kec, v in d.items():
                    rows.append({"kecamatan": kec, "jenjang": JENJANG_LABEL[jj], "rasio_12_bulan_lalu": piv.loc[kec, (jj, prev_date)],
                                 "rasio_terbaru": piv.loc[kec, (jj, self.last_date)], "perubahan": v})
            rows.sort(key=lambda x: -abs(x["perubahan"]))
            return self._wrap("fakta_dataset", {"basis": "historis (12 bulan terakhir)", "daftar": rows[:top_n]}, "dataset bersih")
        self._need("forecast", "prediksi")
        f = self.forecast if not j else self.forecast[self.forecast["jenjang"] == j]
        f = f.assign(abs_delta=f["prediksi_delta"].abs()).sort_values("abs_delta", ascending=False).head(top_n)
        rows = [{"kecamatan": r.kecamatan, "jenjang": JENJANG_LABEL[r.jenjang], "rasio_saat_ini": r.rasio_saat_ini,
                 "prediksi_rasio": r.prediksi_rasio, "prediksi_perubahan": r.prediksi_delta} for r in f.itertuples()]
        return self._wrap("prediksi_model", {"basis": "prediksi 6 bulan", "daftar": rows}, "model XGBoost")

    def combine_cluster_and_forecast(self, cluster_id=None):
        self._need("forecast", "prediksi")
        self._need("labels", "clustering")
        f = self.forecast.merge(self.labels[["kecamatan", "cluster_name"]], on="kecamatan", how="left")
        if cluster_id is not None:
            f = f[f["cluster_id"] == int(cluster_id)]
            if f.empty:
                raise ToolError(f"Tidak ada data untuk cluster_id {cluster_id}.")
        g = (f.groupby(["cluster_id", "cluster_name", "jenjang"])
             .agg(n_kecamatan=("kecamatan", "nunique"), rasio_saat_ini_rata2=("rasio_saat_ini", "mean"),
                  prediksi_rasio_rata2=("prediksi_rasio", "mean"), prediksi_perubahan_rata2=("prediksi_delta", "mean")).reset_index())
        g["jenjang"] = g["jenjang"].map(JENJANG_LABEL)
        return self._wrap("prediksi_model", {"ringkasan": g.to_dict("records")}, "outputs/clustering + model XGBoost",
                          "Rata-rata per cluster menggabungkan fakta (rasio saat ini) dan prediksi model; keduanya tidak boleh dicampur dalam kesimpulan.")

    def summarize_education_condition(self, kecamatan=None):
        s = self._snapshot()
        if kecamatan:
            kec = self.resolve_kecamatan(kecamatan)
            data = self.get_current_ratio(kec)["data"]
            if self.labels is not None:
                data["cluster"] = self.get_cluster_info(kec)["data"]["nama_cluster"]
            if self.forecast is not None:
                data["prediksi"] = self.get_forecast(kec)["data"]["prediksi"]
            return self._wrap("fakta_dataset", data, "dataset bersih + artefak model", "Bagian 'prediksi' adalah hasil model, bukan fakta.")
        tot = s.groupby("jenjang")[["sekolah", "murid", "guru"]].sum()
        tot["rasio_kota"] = tot["murid"] / tot["guru"].replace(0, np.nan)
        data = {"bulan_data": self.last_date, "n_kecamatan": int(s["kecamatan"].nunique()),
                "total_per_jenjang": {JENJANG_LABEL[j]: r.to_dict() for j, r in tot.iterrows()},
                "total_semua_jenjang": {"sekolah": tot["sekolah"].sum(), "murid": tot["murid"].sum(), "guru": tot["guru"].sum()}}
        return self._wrap("fakta_dataset", data, "dataset bersih",
                          "rasio_kota = total murid / total guru pada jenjang tersebut (rasio gabungan, bukan rata-rata rasio kecamatan).")

    def get_recommendation_evidence(self, kecamatan, jenjang=None):
        kec, j = self.resolve_kecamatan(kecamatan), self.resolve_jenjang(jenjang)
        ev: Dict[str, Any] = {"kecamatan": kec, "fakta_dataset": self.get_current_ratio(kec, j)["data"]}
        for jj in ([j] if j else JENJANG):
            try:
                h = self.get_ratio_history(kec, jj, 13)["data"]
                ev.setdefault("riwayat_12_bulan", {})[JENJANG_LABEL[jj]] = h["ringkasan"]
            except ToolError:
                pass
        if self.labels is not None:
            ev["info_cluster"] = self.get_cluster_info(kec)["data"]
        if self.forecast is not None:
            ev["prediksi_model"] = self.compare_current_vs_forecast(kec, j)["data"]["perbandingan"]
            att = self.identify_attention_districts(j, top_n=40)["data"]["daftar"]
            ev["indikator_perhatian_relatif"] = [a for a in att if a["kecamatan"] == kec]
        if self.shap_long is not None and j:
            try:
                ev["interpretasi_model_shap"] = ep.explain_from_shap_long(self.shap_long, kec, j, 5)
            except KeyError:
                pass
        return self._wrap("rekomendasi_bahan", ev, "gabungan dataset, clustering, model, SHAP",
                          "Susun rekomendasi sebagai ALTERNATIF yang dihasilkan AI, berlabel bukan keputusan resmi pemerintah, dan pisahkan fakta, prediksi, interpretasi, serta rekomendasi.")

    # ---------------------------------------------------------------- RAG
    def search_knowledge_base(self, query, top_k=4):
        if self.rag is None:
            raise ToolError("Knowledge base belum tersedia (indeks RAG belum dibangun).")
        hits = self.rag.search(query, top_k=int(top_k or 4))
        if not hits:
            return self._wrap("knowledge_base", {"hasil": [], "pesan": "Informasi tersebut belum tersedia di knowledge base."}, "knowledge_base/")
        return self._wrap("knowledge_base", {"hasil": hits}, "knowledge_base/", "Gunakan hanya teks ini sebagai dasar; sebutkan sumbernya.")
