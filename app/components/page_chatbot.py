from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from components.ui import DISCLAIMER, note, show_df, show_plot
from utils.artifacts import llm_configured, load_tools

EXAMPLES = [
    "Ringkas kondisi pendidikan Surabaya saat ini.",
    "Kecamatan mana yang rasio murid-gurunya tertinggi pada jenjang SD?",
    "Jelaskan cluster Wonokromo dan kecamatan lain di cluster yang sama.",
    "Bagaimana prediksi rasio SMP di Sukolilo enam bulan ke depan, dan faktor apa yang berkontribusi pada model?",
    "Kecamatan mana yang perlu diperhatikan dan apa alternatif rekomendasinya?",
]


def _get_assistant():
    if "eb_assistant" not in st.session_state:
        import assistant as asst
        import llm_providers as lp
        st.session_state["eb_assistant"] = asst.EduBalanceAssistant(lp.get_provider(), load_tools())
    return st.session_state["eb_assistant"]


def _visuals(trace, prefix):
    for i, t in enumerate(trace):
        res = t.get("result", {})
        data = res.get("data") if isinstance(res, dict) else None
        if not isinstance(data, dict) or "error" in res:
            continue
        key = f"{prefix}-{i}"
        try:
            if t["tool"] == "get_ratio_history" and data.get("riwayat"):
                d = pd.DataFrame(data["riwayat"])
                fig = px.line(d, x="bulan", y="rasio", markers=True, title=f"Rasio {data['kecamatan'].title()} - {data['jenjang']}")
                fig.update_layout(template="plotly_white", height=300)
                show_plot(fig, key=key)
            elif t["tool"] == "rank_districts_by_ratio" and data.get("peringkat"):
                d = pd.DataFrame(data["peringkat"])
                fig = px.bar(d.sort_values("nilai"), x="nilai", y="kecamatan", orientation="h",
                             title=f"Peringkat rasio ({data['jenjang']}, {data['basis'].replace('_', ' ')})")
                fig.update_layout(template="plotly_white", height=140 + 26 * len(d))
                show_plot(fig, key=key)
            elif t["tool"] == "get_forecast" and data.get("prediksi"):
                show_df(pd.DataFrame(data["prediksi"]))
            elif t["tool"] == "explain_forecast" and data.get("faktor_teratas"):
                d = pd.DataFrame(data["faktor_teratas"])
                fig = px.bar(d, x="kontribusi_shap_delta", y="deskripsi", orientation="h",
                             title="Kontribusi fitur (SHAP) - penjelasan model, bukan sebab-akibat")
                fig.update_layout(template="plotly_white", height=140 + 30 * len(d))
                show_plot(fig, key=key)
        except Exception:  # noqa: BLE001 - visual bersifat tambahan
            continue


def _render_meta(meta, prefix):
    if not meta:
        return
    for w in meta.get("warnings", []):
        st.warning(w)
    trace = meta.get("trace", [])
    if trace:
        _visuals(trace, prefix)
        with st.expander("Jejak tool dan sumber data"):
            for t in trace:
                st.markdown(f"- `{t['tool']}` {t['arguments']}")
                if isinstance(t["result"], dict) and t["result"].get("error"):
                    st.caption("galat: " + str(t["result"]["error"]))
            if meta.get("sources"):
                st.markdown("**Sumber knowledge base**")
                for s in meta["sources"]:
                    hal = f", hal. {s['halaman']}" if s.get("halaman") else ""
                    st.markdown(f"- {s['sumber']}{hal} (skor {s['skor']})")


def render(ctx):
    st.title("Asisten AI EduBalance")
    note(DISCLAIMER + " Angka pada jawaban berasal dari tool (dataset, clustering, model XGBoost, SHAP); periksa jejak tool.")

    tools = load_tools()
    if tools.problems:
        with st.expander("Artefak yang belum lengkap (sebagian tool tidak tersedia)"):
            for p in tools.problems:
                st.write("-", p)
    if tools.rag is None:
        st.info("Knowledge base (RAG) belum tersedia: jalankan 03_llm_integration.ipynb untuk membangun indeks. Tool data tetap berfungsi.")
    if not llm_configured():
        st.warning("LLM belum dikonfigurasi. Isi LLM_PROVIDER, LLM_MODEL, dan API key melalui file .env atau st.secrets (lihat README), lalu muat ulang.")
        return

    max_msgs = int(os.environ.get("EDUBALANCE_MAX_MESSAGES", 40))
    st.session_state.setdefault("eb_messages", [])
    msgs = st.session_state["eb_messages"]

    cols = st.columns([4, 1])
    with cols[1]:
        if st.button("Hapus percakapan", key="eb_clear"):
            st.session_state["eb_messages"] = []
            st.rerun()
    with cols[0]:
        with st.expander("Contoh pertanyaan"):
            for i, ex in enumerate(EXAMPLES):
                if st.button(ex, key=f"eb_ex_{i}"):
                    st.session_state["eb_pending"] = ex

    for i, m in enumerate(msgs):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            _render_meta(m.get("meta"), f"hist{i}")

    pending = st.session_state.pop("eb_pending", None)
    q = st.chat_input("Tanyakan tentang kondisi pendidikan, cluster, prediksi, atau rekomendasi...", max_chars=1500) or pending
    if not q:
        return
    if sum(1 for m in msgs if m["role"] == "user") >= max_msgs:
        st.error(f"Batas {max_msgs} pertanyaan per sesi tercapai. Hapus percakapan untuk memulai lagi.")
        return

    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            bot = _get_assistant()
        except Exception as e:  # noqa: BLE001
            st.error(f"Tidak dapat menyiapkan LLM: {e}")
            return
        with st.spinner("EduBalance sedang menganalisis data..."):
            ans = bot.ask(q, history=[{"role": m["role"], "content": m["content"]} for m in msgs])
        if ans.error and not ans.text:
            st.error(ans.error)
            return
        st.markdown(ans.text)
        if ans.error:
            st.error(ans.error)
        meta = {"trace": ans.tool_trace, "sources": ans.sources, "warnings": ans.warnings}
        _render_meta(meta, f"new{len(msgs)}")
    msgs.append({"role": "user", "content": q})
    msgs.append({"role": "assistant", "content": ans.text, "meta": meta})
