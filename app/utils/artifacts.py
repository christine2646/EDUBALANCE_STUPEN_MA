"""Pemuatan artefak untuk aplikasi (hanya inferensi/pembacaan, tidak ada training)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

UTILS_DIR = Path(__file__).resolve().parent
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

import edu_common as ec  # noqa: E402
import edu_panel as ep  # noqa: E402

SECRET_KEYS = ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_API_KEY",
               "LLM_TEMPERATURE", "LLM_MAX_TOKENS", "LLM_MAX_TOKENS_PARAM", "EDUBALANCE_MAX_MESSAGES")


def apply_secrets() -> None:
    """Menyalin st.secrets ke environment (tanpa menampilkan nilainya). Environment/.env tetap diprioritaskan."""
    try:
        for k in SECRET_KEYS:
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # noqa: BLE001 - tidak ada secrets.toml
        pass


def missing_artifacts() -> List[str]:
    need = [ec.PROCESSED_WIDE, ec.CLUSTER_PATHS["kmeans"], ec.CLUSTER_PATHS["preprocessor"], ec.CLUSTER_PATHS["metadata"],
            ec.CLUSTER_PATHS["labels"], ec.CLUSTER_PATHS["profile"], ep.PRED_PATHS["model_final"], ep.PRED_PATHS["metadata"],
            ec.PANEL_CSV, ep.PRED_PATHS["eval_overall"], ep.PRED_PATHS["shap_forecast_long"]]
    return [str(Path(p).relative_to(ec.PROJECT_ROOT)) for p in need if not Path(p).exists()]


def _read_csv(path, **kw) -> Optional[pd.DataFrame]:
    return pd.read_csv(path, **kw) if Path(path).exists() else None


@st.cache_resource(show_spinner="Memuat artefak EduBalance...")
def load_context() -> Dict:
    """Memuat semua artefak sekali. Halaman TIDAK boleh mengubah DataFrame ini (gunakan .copy())."""
    ctx: Dict = {"problems": []}
    wide = ec.load_clean_wide()
    long = ec.to_long(wide)
    ctx.update(wide=wide, long=long, last_date=long["date"].max())

    try:
        ctx["labels"] = pd.read_csv(ec.CLUSTER_PATHS["labels"])
        ctx["profile"] = pd.read_csv(ec.CLUSTER_PATHS["profile"])
        ctx["features_table"] = pd.read_csv(ec.CLUSTER_PATHS["features_table"])
        ctx["pca"] = _read_csv(ec.CLUSTER_PATHS["pca"])
        ctx["cluster_eval"] = _read_csv(ec.CLUSTER_PATHS["evaluation"])
        ctx["cluster_meta"] = ec.load_json(ec.CLUSTER_PATHS["metadata"])
        ctx["selected"] = ec.load_json(ec.CLUSTER_PATHS["features"])["selected_features"]
    except FileNotFoundError as e:
        ctx["problems"].append(f"Clustering: {e}")

    try:
        bundle = ep.PredictionBundle.load("model_final")
        fc = bundle.forecast_latest()
        if "labels" in ctx:
            fc = fc.merge(ctx["labels"][["kecamatan", "cluster_id", "cluster_name"]], on="kecamatan", how="left")
        ctx.update(forecast=fc, pred_meta=bundle.meta, panel=bundle.panel)
        ctx["backtest"] = _read_csv(ep.PRED_PATHS["backtest"], parse_dates=["date", "target_date"])
        ctx["eval_overall"] = ec.load_json(ep.PRED_PATHS["eval_overall"]) if ep.PRED_PATHS["eval_overall"].exists() else None
        ctx["eval_by_jenjang"] = _read_csv(ep.PRED_PATHS["eval_by_jenjang"])
        ctx["eval_by_kecamatan"] = _read_csv(ep.PRED_PATHS["eval_by_kecamatan"])
        ctx["shap_importance"] = _read_csv(ep.PRED_PATHS["shap_importance_grouped"])
        ctx["shap_long"] = _read_csv(ep.PRED_PATHS["shap_forecast_long"])
    except FileNotFoundError as e:
        ctx["problems"].append(f"Prediksi: {e}")
    return ctx


@st.cache_resource(show_spinner="Menyiapkan knowledge base dan tools...")
def load_tools():
    import edu_tools as et
    retriever = None
    try:
        import rag
        retriever = rag.RAGRetriever()
    except FileNotFoundError:
        retriever = None
    except Exception:  # noqa: BLE001 - paket embedding belum terpasang, dsb.
        retriever = None
    return et.EduTools.load(rag=retriever)


def llm_configured() -> bool:
    import llm_providers as lp
    lp.load_env()
    has_key = any(os.environ.get(k) for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_API_KEY"))
    return bool(os.environ.get("LLM_PROVIDER") and os.environ.get("LLM_MODEL") and has_key)


@st.cache_resource(show_spinner=False)
def load_geojson():
    """GeoJSON batas kecamatan (opsional). Letakkan di data/raw/surabaya_kecamatan.geojson. Properti nama dideteksi otomatis."""
    path = ec.DATA_RAW / "surabaya_kecamatan.geojson"
    if not path.exists():
        return None
    gj = json.loads(path.read_text(encoding="utf-8"))
    names = {ec.normalize_name(k) for k in ec.load_clean_wide()["kecamatan"].unique()}
    props = {}
    for ft in gj.get("features", []):
        for k, v in (ft.get("properties") or {}).items():
            props.setdefault(k, set()).add(ec.normalize_name(v))
    if not props:
        return None
    best = max(props, key=lambda k: len(props[k] & names))
    if len(props[best] & names) < max(3, len(names) // 3):
        return None
    for ft in gj["features"]:
        ft["properties"]["_kec_norm"] = ec.normalize_name(ft["properties"].get(best, ""))
    return gj
