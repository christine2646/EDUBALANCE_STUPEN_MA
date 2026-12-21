"""Komponen tampilan umum: CSS, kartu KPI, pembungkus plotly/dataframe yang kompatibel lintas versi Streamlit."""
from __future__ import annotations

import html

import streamlit as st

PALETTE = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#be185d", "#65a30d"]
DISCLAIMER = ("Analisis ini adalah alat bantu berbasis data. Hasil prediksi, cluster, dan rekomendasi AI bukan keputusan "
              "atau proyeksi resmi pemerintah.")

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1300px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.eb-kpi {border: 1px solid rgba(128,128,128,0.25); border-radius: 14px; padding: 14px 18px; background: rgba(128,128,128,0.05);}
.eb-kpi .l {font-size: 0.78rem; opacity: 0.7; text-transform: uppercase; letter-spacing: .04em;}
.eb-kpi .v {font-size: 1.7rem; font-weight: 650; line-height: 1.25;}
.eb-kpi .s {font-size: 0.78rem; opacity: 0.65;}
.eb-note {border-left: 4px solid #2563eb; padding: 8px 14px; background: rgba(37,99,235,0.07); border-radius: 6px; font-size: 0.9rem;}
.eb-tag {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.75rem; background: rgba(37,99,235,0.12); margin-right: 6px;}
@media (max-width: 700px) {.eb-kpi .v {font-size: 1.3rem;}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(f"<div class='eb-kpi'><div class='l'>{html.escape(label)}</div><div class='v'>{html.escape(value)}</div>"
                f"<div class='s'>{html.escape(sub)}</div></div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='eb-note'>{html.escape(text)}</div>", unsafe_allow_html=True)


def show_plot(fig, key=None) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=kw.pop("hide_index", True), **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=kw.pop("hide_index", True), **kw)


def fmt_int(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".") if x == x else "-"


def fmt_num(x, d=2) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".") if x == x else "-"
