"""Fungsi pembuat grafik Plotly (murni tampilan; tidak melakukan pengolahan data berat)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from components.ui import PALETTE
from edu_common import JENJANG_LABEL


def _style(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def cluster_distribution(labels: pd.DataFrame):
    d = labels.groupby(["cluster_id", "cluster_name"]).size().reset_index(name="jumlah_kecamatan")
    d["cluster"] = "C" + d["cluster_id"].astype(str)
    fig = px.bar(d, x="cluster", y="jumlah_kecamatan", color="cluster_name", text="jumlah_kecamatan",
                 color_discrete_sequence=PALETTE, title="Jumlah kecamatan per cluster")
    fig.update_layout(showlegend=True, xaxis_title="", yaxis_title="kecamatan")
    return _style(fig)


def city_ratio_by_jenjang(snapshot: pd.DataFrame):
    g = snapshot[snapshot["jenjang_aktif"]].groupby("jenjang")[["murid", "guru"]].sum()
    g["rasio"] = g["murid"] / g["guru"]
    g = g.reset_index()
    g["jenjang"] = g["jenjang"].map(JENJANG_LABEL)
    fig = px.bar(g, x="jenjang", y="rasio", text=g["rasio"].round(2), color="jenjang", color_discrete_sequence=PALETTE,
                 title="Rasio murid-guru gabungan kota (kecamatan dengan jenjang valid)")
    fig.update_layout(showlegend=False, yaxis_title="murid per guru", xaxis_title="")
    return _style(fig)


def ratio_trend(long: pd.DataFrame):
    a = long[long["jenjang_aktif"]].groupby(["date", "jenjang"])[["murid", "guru"]].sum().reset_index()
    a["rasio"] = a["murid"] / a["guru"]
    a["jenjang"] = a["jenjang"].map(JENJANG_LABEL)
    fig = px.line(a, x="date", y="rasio", color="jenjang", color_discrete_sequence=PALETTE, title="Tren rasio murid-guru gabungan kota")
    fig.update_layout(xaxis_title="", yaxis_title="murid per guru")
    return _style(fig)


def ratio_box(snapshot: pd.DataFrame):
    d = snapshot[snapshot["rasio"].notna()].copy()
    d["jenjang"] = d["jenjang"].map(JENJANG_LABEL)
    fig = px.box(d, x="jenjang", y="rasio", points="all", hover_name="kecamatan", color="jenjang",
                 color_discrete_sequence=PALETTE, title="Sebaran rasio murid-guru antar kecamatan")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="murid per guru")
    return _style(fig)


def top_ratio_bar(snapshot: pd.DataFrame, jenjang: str, n: int = 10, highest: bool = True):
    d = snapshot[(snapshot["jenjang"] == jenjang) & snapshot["rasio"].notna()].sort_values("rasio", ascending=not highest).head(n)
    fig = px.bar(d.sort_values("rasio"), x="rasio", y="kecamatan", orientation="h", text=d.sort_values("rasio")["rasio"].round(2),
                 title=f"{n} kecamatan dengan rasio {'tertinggi' if highest else 'terendah'} - {JENJANG_LABEL[jenjang]}",
                 color_discrete_sequence=[PALETTE[0]])
    fig.update_layout(xaxis_title="murid per guru", yaxis_title="")
    return _style(fig, 420)


def cluster_heatmap(profile: pd.DataFrame, selected):
    p = profile[profile["dipakai_clustering"]].pivot_table(index="cluster_name", columns="fitur", values="z_mean_vs_kota")[list(selected)]
    fig = px.imshow(p.round(2), color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5, aspect="auto", text_auto=True,
                    title="z-score rata-rata cluster pada fitur terpilih (relatif terhadap seluruh kecamatan)")
    return _style(fig, 120 + 70 * len(p))


def pca_scatter(pca: pd.DataFrame, labels: pd.DataFrame):
    d = pca.merge(labels[["kecamatan", "cluster_name"]], on="kecamatan", how="left")
    fig = px.scatter(d, x="PC1", y="PC2", color="cluster_name", hover_name="kecamatan", text="kecamatan",
                     color_discrete_sequence=PALETTE, title="Proyeksi PCA 2D kecamatan")
    fig.update_traces(textposition="top center", marker=dict(size=11), textfont=dict(size=9))
    return _style(fig, 520)


def feature_compare_bar(row_vals: pd.DataFrame):
    fig = go.Figure()
    fig.add_bar(name="kecamatan", x=row_vals["fitur"], y=row_vals["nilai_kecamatan"], marker_color=PALETTE[0])
    fig.add_bar(name="rata-rata cluster", x=row_vals["fitur"], y=row_vals["rata2_cluster"], marker_color=PALETTE[1])
    fig.add_bar(name="rata-rata kota", x=row_vals["fitur"], y=row_vals["rata2_kota"], marker_color="#9ca3af")
    fig.update_layout(barmode="group", title="Nilai fitur: kecamatan vs cluster vs kota")
    return _style(fig, 420)


def choropleth(geojson, df: pd.DataFrame, value_col: str, title: str, categorical: bool = False):
    d = df.copy()
    d["_kec_norm"] = d["kecamatan"].map(lambda s: "".join(ch for ch in str(s).upper() if ch.isalnum()))
    kw = dict(geojson=geojson, locations="_kec_norm", featureidkey="properties._kec_norm", hover_name="kecamatan", title=title)
    fig = px.choropleth(d, color=value_col, color_discrete_sequence=PALETTE if categorical else None, **kw) if categorical \
        else px.choropleth(d, color=value_col, color_continuous_scale="YlOrRd", **kw)
    fig.update_geos(fitbounds="locations", visible=False)
    return _style(fig, 520)


def history_forecast(hist: pd.DataFrame, fc_row: pd.Series, backtest: pd.DataFrame | None = None):
    fig = go.Figure()
    fig.add_scatter(x=hist["date"], y=hist["rasio"], mode="lines", name="rasio historis", line=dict(color="#374151"))
    if backtest is not None and len(backtest):
        t = backtest[backtest["split"] == "test"]
        if len(t):
            fig.add_scatter(x=t["target_date"], y=t["pred_rasio"], mode="markers", name="prediksi backtest (uji)",
                            marker=dict(color="#d97706", symbol="x", size=8))
    fig.add_scatter(x=[fc_row["origin_date"], fc_row["target_date"]], y=[fc_row["rasio_saat_ini"], fc_row["prediksi_rasio"]],
                    mode="lines+markers", name="prediksi 6 bulan", line=dict(color="#dc2626", dash="dash"))
    fig.update_layout(title=f"{str(fc_row['kecamatan']).title()} - {JENJANG_LABEL[fc_row['jenjang']]}: rasio historis dan prediksi",
                      yaxis_title="murid per guru", xaxis_title="")
    return _style(fig, 420)


def shap_bar(df: pd.DataFrame, value_col: str, label_col: str, title: str, signed: bool = False):
    d = df.copy()
    d = d.reindex(d[value_col].abs().sort_values().index) if signed else d.sort_values(value_col)
    colors = [("#dc2626" if v > 0 else "#2563eb") for v in d[value_col]] if signed else PALETTE[0]
    fig = go.Figure(go.Bar(x=d[value_col], y=d[label_col], orientation="h", marker_color=colors))
    fig.update_layout(title=title, xaxis_title="kontribusi SHAP (satuan: delta rasio)" if signed else "rata-rata |SHAP|")
    return _style(fig, 150 + 28 * len(d))


def simple_line(df: pd.DataFrame, x: str, y: str, title: str):
    fig = px.line(df, x=x, y=y, markers=True, title=title, color_discrete_sequence=PALETTE)
    return _style(fig, 340)


def simple_bar_h(df: pd.DataFrame, x: str, y: str, title: str):
    fig = px.bar(df.sort_values(x), x=x, y=y, orientation="h", title=title, color_discrete_sequence=PALETTE)
    return _style(fig, 120 + 28 * len(df))
