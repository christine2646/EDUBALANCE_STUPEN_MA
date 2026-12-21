"""EduBalance Surabaya - aplikasi Streamlit (hanya inferensi; tidak ada training saat aplikasi berjalan)."""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
for p in (APP_DIR, APP_DIR / "utils"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="EduBalance Surabaya", page_icon="📚", layout="wide", initial_sidebar_state="expanded")

from components import page_chatbot, page_clustering, page_dashboard, page_explorer, page_predictive  # noqa: E402
from components.ui import DISCLAIMER, inject_css  # noqa: E402
from utils import artifacts  # noqa: E402

PAGES = {
    "Dashboard": page_dashboard,
    "Analisis Clustering": page_clustering,
    "Analisis Prediktif": page_predictive,
    "Asisten AI": page_chatbot,
    "Data Explorer": page_explorer,
}


def main():
    inject_css()
    artifacts.apply_secrets()

    with st.sidebar:
        st.markdown("## 📚 EduBalance")
        st.caption("Analisis ketimpangan pendidikan dan prediksi rasio murid-guru antar kecamatan, Kota Surabaya")
        choice = st.radio("Menu", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.caption(DISCLAIMER)

    missing = artifacts.missing_artifacts()
    if missing and choice != "Data Explorer":
        st.error("Sebagian artefak belum tersedia. Jalankan Notebook 1-3 terlebih dahulu.")
        st.code("\n".join(missing))
        if choice == "Dashboard":
            st.stop()

    try:
        ctx = artifacts.load_context()
    except FileNotFoundError as e:
        st.error(f"Data tidak ditemukan: {e}")
        st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"Gagal memuat artefak: {type(e).__name__}: {e}")
        st.stop()

    try:
        PAGES[choice].render(ctx)
    except Exception as e:  # noqa: BLE001
        st.error(f"Terjadi kesalahan saat menampilkan halaman '{choice}': {type(e).__name__}: {e}")
        with st.expander("Detail teknis"):
            st.exception(e)


main()
