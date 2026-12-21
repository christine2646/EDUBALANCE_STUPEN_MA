from __future__ import annotations

import streamlit as st

from components.ui import show_df, show_plot
from edu_common import JENJANG, JENJANG_LABEL


def render(ctx):
    st.title("Data Explorer")
    long = ctx["long"]
    st.caption("Data bersih (rasio dihitung ulang = murid / guru). Baris bertanda 'diimputasi' berasal dari interpolasi celah pendek.")

    c1, c2 = st.columns(2)
    kecs = c1.multiselect("Kecamatan", sorted(long["kecamatan"].unique()), format_func=str.title, key="ex_k")
    jens = c2.multiselect("Jenjang", JENJANG, default=JENJANG, format_func=lambda x: JENJANG_LABEL[x], key="ex_j")
    dmin, dmax = long["date"].min().to_pydatetime(), long["date"].max().to_pydatetime()
    rng = st.slider("Periode", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="MMM YYYY", key="ex_r")
    only_valid = st.checkbox("Hanya baris dengan rasio valid", value=False, key="ex_v")

    d = long[(long["date"] >= rng[0]) & (long["date"] <= rng[1]) & long["jenjang"].isin(jens)]
    if kecs:
        d = d[d["kecamatan"].isin(kecs)]
    if only_valid:
        d = d[d["rasio"].notna()]
    if d.empty:
        st.warning("Tidak ada data untuk filter yang dipilih.")
        return

    out = d[["date", "kecamatan", "jenjang", "sekolah", "murid", "guru", "rasio", "is_imputed", "row_status"]].copy()
    out["jenjang"] = out["jenjang"].map(JENJANG_LABEL)
    out["kecamatan"] = out["kecamatan"].str.title()
    out["bulan"] = out["date"].dt.strftime("%Y-%m")
    out = out.drop(columns=["date"]).rename(columns={"is_imputed": "diimputasi"})
    out = out[["bulan", "kecamatan", "jenjang", "sekolah", "murid", "guru", "rasio", "diimputasi", "row_status"]]
    st.write(f"{len(out):,} baris".replace(",", "."))
    show_df(out.sort_values(["bulan", "kecamatan", "jenjang"]).round(3), height=420)
    st.download_button("Unduh CSV (hasil filter)", out.to_csv(index=False).encode("utf-8"), "edubalance_data_terfilter.csv", "text/csv")

    series = d[d["rasio"].notna()].copy()
    if not series.empty:
        series["seri"] = series["kecamatan"].str.title() + " - " + series["jenjang"].map(JENJANG_LABEL)
        if series["seri"].nunique() <= 12:
            import plotly.express as px
            fig = px.line(series, x="date", y="rasio", color="seri", title="Rasio murid-guru menurut filter")
            fig.update_layout(template="plotly_white", height=420, yaxis_title="murid per guru", xaxis_title="")
            show_plot(fig, key="ex_line")
        else:
            st.caption("Grafik ditampilkan bila jumlah deret terpilih <= 12. Persempit filter kecamatan/jenjang.")
