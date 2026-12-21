from __future__ import annotations

import pandas as pd
import streamlit as st

from components import charts
from components.ui import note, show_df, show_plot
from utils.artifacts import load_geojson


def render(ctx):
    st.title("Analisis Clustering Kecamatan")
    if "labels" not in ctx:
        st.error("Artefak clustering belum tersedia. Jalankan 01_clustering_modeling.ipynb. " + "; ".join(ctx["problems"]))
        return
    labels, profile, sel, meta = ctx["labels"], ctx["profile"], ctx["selected"], ctx["cluster_meta"]
    st.caption(f"K-Means dengan {meta['n_clusters']} cluster pada {meta['n_kecamatan']} kecamatan. Kondisi saat ini = rata-rata "
               f"{meta['window_months']} bulan terakhir ({meta['window_start']} s.d. {meta['as_of']}).")

    t1, t2, t3, t4 = st.tabs(["Distribusi & peta", "Profil cluster", "Perbandingan antar-cluster", "Detail kecamatan"])

    with t1:
        a, b = st.columns([1, 1])
        with a:
            show_plot(charts.cluster_distribution(labels), key="cl_dist")
        with b:
            if ctx.get("pca") is not None:
                show_plot(charts.pca_scatter(ctx["pca"], labels), key="cl_pca")
        gj = load_geojson()
        if gj is not None:
            show_plot(charts.choropleth(gj, labels.assign(cluster=labels["cluster_name"]), "cluster", "Peta cluster kecamatan", categorical=True), key="cl_map")
        else:
            st.info("Peta tidak ditampilkan: dataset tidak memuat data geografis. Letakkan GeoJSON batas kecamatan di data/raw/surabaya_kecamatan.geojson untuk mengaktifkannya.")
        st.subheader("Anggota cluster")
        show_df(labels.groupby(["cluster_id", "cluster_name"])["kecamatan"].apply(lambda s: ", ".join(s.str.title())).reset_index()
                .rename(columns={"kecamatan": "anggota"}))

    with t2:
        for cid in sorted(labels["cluster_id"].unique()):
            p = profile[(profile["cluster_id"] == cid) & (profile["dipakai_clustering"])]
            with st.expander(f"{p['cluster_name'].iloc[0]} ({int(p['n_kecamatan'].iloc[0])} kecamatan)", expanded=(cid == 0)):
                st.write("Anggota:", ", ".join(labels.loc[labels["cluster_id"] == cid, "kecamatan"].str.title()))
                show_df(p[["fitur", "kelompok", "mean", "median", "z_mean_vs_kota"]].round(3)
                        .rename(columns={"mean": "rata-rata", "z_mean_vs_kota": "z vs kota"}))
        note("Nama cluster dibuat otomatis dari z-score karakteristik aktual. Cluster bersifat deskriptif, bukan penilaian mutu pendidikan.")

    with t3:
        show_plot(charts.cluster_heatmap(profile, sel), key="cl_heat")
        piv = profile[profile["dipakai_clustering"]].pivot_table(index="fitur", columns="cluster_id", values="mean")
        st.write("Rata-rata fitur terpilih per cluster (satuan asli)")
        show_df(piv.round(3).reset_index(), hide_index=True)
        if ctx.get("cluster_eval") is not None:
            with st.expander("Evaluasi pemilihan jumlah cluster"):
                show_df(ctx["cluster_eval"].round(4))

    with t4:
        kec = st.selectbox("Kecamatan", sorted(labels["kecamatan"]), format_func=str.title, key="cl_kec")
        row = labels[labels["kecamatan"] == kec].iloc[0]
        st.markdown(f"**{kec.title()}** termasuk **{row['cluster_name']}**")
        ft = ctx["features_table"].set_index("kecamatan")
        pc = profile[(profile["cluster_id"] == row["cluster_id"]) & (profile["dipakai_clustering"])].set_index("fitur")
        comp = pd.DataFrame({"fitur": [f for f in sel if f in ft.columns],
                             "nilai_kecamatan": [ft.loc[kec, f] for f in sel if f in ft.columns],
                             "rata2_cluster": [pc.loc[f, "mean"] for f in sel if f in ft.columns],
                             "rata2_kota": [ft[f].mean() for f in sel if f in ft.columns]})
        show_df(comp.round(3))
        show_plot(charts.feature_compare_bar(comp), key="cl_comp")
        st.caption("Perbandingan memakai satuan asli; fitur berbeda skala sehingga bandingkan tiap fitur secara terpisah.")
