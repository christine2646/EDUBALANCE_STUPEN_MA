from __future__ import annotations

import streamlit as st

from components import charts
from components.ui import DISCLAIMER, fmt_int, fmt_num, kpi, note, show_df, show_plot
from edu_common import JENJANG, JENJANG_LABEL


def render(ctx):
    long, last = ctx["long"], ctx["last_date"]
    snap = long[long["date"] == last]
    st.title("EduBalance Surabaya")
    st.caption(f"Ringkasan kondisi pendidikan Kota Surabaya - data bulan {last.strftime('%B %Y')} "
               f"(periode {long['date'].min().strftime('%b %Y')} s.d. {last.strftime('%b %Y')})")

    tot = snap[["sekolah", "murid", "guru"]].sum()
    c = st.columns(5)
    with c[0]:
        kpi("Kecamatan", fmt_int(snap["kecamatan"].nunique()))
    with c[1]:
        kpi("Sekolah", fmt_int(tot["sekolah"]), "SD + SMP + MI + MTs")
    with c[2]:
        kpi("Murid", fmt_int(tot["murid"]))
    with c[3]:
        kpi("Guru", fmt_int(tot["guru"]))
    with c[4]:
        kpi("Murid per guru (gabungan)", fmt_num(tot["murid"] / tot["guru"]), "semua jenjang")

    st.write("")
    a, b = st.columns(2)
    with a:
        show_plot(charts.city_ratio_by_jenjang(snap), key="dash_city_ratio")
    with b:
        if "labels" in ctx:
            show_plot(charts.cluster_distribution(ctx["labels"]), key="dash_cluster_dist")
        else:
            st.info("Artefak clustering belum tersedia (jalankan Notebook 1).")

    a, b = st.columns(2)
    with a:
        show_plot(charts.ratio_trend(long), key="dash_trend")
    with b:
        show_plot(charts.ratio_box(snap), key="dash_box")

    st.subheader("Kecamatan dengan rasio tertinggi dan terendah")
    j = st.selectbox("Jenjang", JENJANG, format_func=lambda x: JENJANG_LABEL[x], key="dash_j")
    a, b = st.columns(2)
    with a:
        show_plot(charts.top_ratio_bar(snap, j, 8, True), key="dash_top")
    with b:
        show_plot(charts.top_ratio_bar(snap, j, 8, False), key="dash_bottom")

    if "forecast" in ctx:
        st.subheader("Ringkasan prediksi enam bulan ke depan")
        f = ctx["forecast"]
        g = f.groupby("jenjang").agg(rasio_saat_ini_rata2=("rasio_saat_ini", "mean"), prediksi_rasio_rata2=("prediksi_rasio", "mean"),
                                     prediksi_perubahan_rata2=("prediksi_delta", "mean"), n_kecamatan=("kecamatan", "nunique")).reset_index()
        g["jenjang"] = g["jenjang"].map(JENJANG_LABEL)
        show_df(g.round(2))
        st.caption(f"Prediksi untuk bulan {f['target_date'].iloc[0].strftime('%B %Y')}. Rata-rata sederhana antar-kecamatan; ini hasil model, bukan fakta.")
    note(DISCLAIMER)
    if ctx["problems"]:
        with st.expander("Artefak yang belum lengkap"):
            for p in ctx["problems"]:
                st.write("-", p)
