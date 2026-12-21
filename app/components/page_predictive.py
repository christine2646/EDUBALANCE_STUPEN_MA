from __future__ import annotations

import pandas as pd
import streamlit as st

import edu_panel as ep
from components import charts
from components.ui import DISCLAIMER, fmt_num, kpi, note, show_df, show_plot
from edu_common import JENJANG, JENJANG_LABEL


def render(ctx):
    st.title("Analisis Prediktif Rasio Murid-Guru")
    if "forecast" not in ctx:
        st.error("Artefak prediksi belum tersedia. Jalankan 02_predictive_modeling.ipynb. " + "; ".join(ctx["problems"]))
        return
    fc, panel, meta = ctx["forecast"], ctx["panel"], ctx["pred_meta"]
    st.caption(f"Model XGBoost memprediksi rasio {meta['horizon_months']} bulan ke depan: dari {meta['titik_asal_prediksi_terbaru']} "
               f"ke {meta['tanggal_target_prediksi_terbaru']}.")

    f1, f2 = st.columns(2)
    jen = f1.selectbox("Jenjang", [j for j in JENJANG if (fc["jenjang"] == j).any()], format_func=lambda x: JENJANG_LABEL[x], key="pr_j")
    kecs = sorted(fc.loc[fc["jenjang"] == jen, "kecamatan"].unique())
    kec = f2.selectbox("Kecamatan", kecs, format_func=str.title, key="pr_k")
    row = fc[(fc["kecamatan"] == kec) & (fc["jenjang"] == jen)].iloc[0]

    c = st.columns(3)
    with c[0]:
        kpi("Rasio saat ini", fmt_num(row["rasio_saat_ini"]), f"bulan {row['origin_date'].strftime('%b %Y')} (fakta dataset)")
    with c[1]:
        kpi("Prediksi rasio", fmt_num(row["prediksi_rasio"]), f"bulan {row['target_date'].strftime('%b %Y')} (hasil model)")
    with c[2]:
        kpi("Perubahan prediksi", f"{row['prediksi_delta']:+.2f}".replace(".", ","), "prediksi - saat ini")

    hist = panel[(panel["kecamatan"] == kec) & (panel["jenjang"] == jen)].sort_values("date")
    bt = ctx.get("backtest")
    bt = bt[(bt["kecamatan"] == kec) & (bt["jenjang"] == jen)] if bt is not None else None
    show_plot(charts.history_forecast(hist, row, bt), key="pr_hist")

    t1, t2, t3 = st.tabs(["Prediksi seluruh kecamatan", "Evaluasi model", "Penjelasan faktor (SHAP)"])
    with t1:
        d = fc[fc["jenjang"] == jen][["kecamatan", "rasio_saat_ini", "prediksi_rasio", "prediksi_delta"]].copy()
        d["kecamatan"] = d["kecamatan"].str.title()
        show_df(d.sort_values("prediksi_rasio", ascending=False).round(3))
        show_plot(charts.simple_bar_h(d.rename(columns={"prediksi_delta": "perubahan_prediksi"}), "perubahan_prediksi", "kecamatan",
                                      f"Perubahan rasio prediksi - {JENJANG_LABEL[jen]}"), key="pr_delta")

    with t2:
        ev = ctx.get("eval_overall")
        if ev:
            tbl = pd.DataFrame(ev["ringkasan"])
            st.write("Evaluasi pada data validasi dan uji (model vs baseline persistence)")
            show_df(tbl.round(4))
            st.info(ev["verdict_otomatis"])
        st.write("Periode:", {k: " s.d. ".join(v) for k, v in meta["periode_split"].items()})
        if ctx.get("eval_by_jenjang") is not None:
            st.write("Per jenjang (data uji)")
            show_df(ctx["eval_by_jenjang"].round(4))
        if ctx.get("eval_by_kecamatan") is not None:
            with st.expander("Per kecamatan (data uji)"):
                show_df(ctx["eval_by_kecamatan"].round(4))
        note("Baseline persistence = rasio masa depan dianggap sama dengan rasio saat ini. Bandingkan model terhadap baseline sebelum mengandalkan prediksi.")

    with t3:
        if ctx.get("shap_long") is not None:
            sl = ctx["shap_long"]
            ex = ep.explain_from_shap_long(sl, kec, jen, 10)
            d = pd.DataFrame(ex["faktor_teratas"])
            d["fitur_label"] = d["deskripsi"]
            show_plot(charts.shap_bar(d.reset_index(drop=True), "kontribusi_shap_delta", "fitur_label",
                                      f"Faktor teratas - {kec.title()} ({JENJANG_LABEL[jen]})", signed=True), key="pr_shap_local")
            show_df(d[["deskripsi", "nilai_fitur", "kontribusi_shap_delta", "arah"]].round(3))
            st.caption(f"Nilai dasar model (delta): {ex['nilai_dasar_model_delta']:+.3f}; total kontribusi: {ex['total_kontribusi_shap_delta']:+.3f}.")
        if ctx.get("shap_importance") is not None:
            gi = ctx["shap_importance"].head(15).reset_index(drop=True)
            show_plot(charts.shap_bar(gi, "mean_abs_shap", "deskripsi", "Pengaruh global fitur terhadap model (mean |SHAP|)"), key="pr_shap_global")
        note(ep.SHAP_DISCLAIMER)
    st.caption(DISCLAIMER)
