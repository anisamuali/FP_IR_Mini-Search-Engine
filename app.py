"""Antarmuka pencarian (Streamlit) untuk Mesin Pencari Artikel Ilmiah dengan Multi-stage Ranking.

Jalankan dari folder proyek:  streamlit run app.py
"""
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.config import SEED, Config
from src.data import load_corpus
from src.rerank import CrossEncoderReranker
from src.retrieval import BM25Retriever
from src.utils import get_device, set_seed

cfg = Config()
MODE_MULTI = "BM25 + Cross-Encoder (multi-stage)"
MODE_BM25 = "Hanya BM25"
MODE_BANDING = "Bandingkan keduanya"

st.set_page_config(page_title="Mesin Pencari Artikel Ilmiah", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------------------- utilitas
def cari_file_korpus() -> str:
    for nama in ("korpusIR.csv", "korpusIR.xlsx", "korpusIR.json", "korpusIR.jsonl"):
        p = ROOT / "data" / nama
        if p.exists():
            return str(p)
    return str(ROOT / cfg.corpus_path)


def aman(teks) -> str:
    # Judul/abstrak arXiv memuat LaTeX ($...$) dan karakter markdown; di-escape agar tampil apa adanya
    return re.sub(r"([\\`*_{}\[\]()#+!$<>|~])", r"\\\1", str(teks))


def contoh_query():
    p = ROOT / cfg.queries_path
    if p.exists():
        try:
            return pd.read_csv(p, dtype=str)["query"].dropna().tolist()
        except Exception:
            return []
    return []


@st.cache_resource(show_spinner="Memuat korpus dan membangun indeks BM25...")
def muat_bm25(path: str, k1: float, b: float):
    set_seed(SEED)
    df = load_corpus(path)
    t0 = time.perf_counter()
    retriever = BM25Retriever(df, k1, b)
    return df, retriever, time.perf_counter() - t0


@st.cache_resource(show_spinner="Memuat model Cross-Encoder (pertama kali perlu unduh dari Hugging Face)...")
def muat_reranker(path: str, model_name: str, device: str, _df):
    return CrossEncoderReranker(_df, model_name, device, cfg.ce_max_length, cfg.ce_batch_size)


@st.cache_data(show_spinner="Mencari...", max_entries=64)
def jalankan_pencarian(query: str, k_kandidat: int, pakai_ce: bool, path: str, k1: float, b: float, _retriever, _reranker):
    t0 = time.perf_counter()
    bm25_df = _retriever.search(query, k_kandidat)
    t1 = time.perf_counter()
    ce_df, t_ce = None, 0.0
    if pakai_ce:
        ce_df = _reranker.rerank(query, bm25_df)
        t_ce = time.perf_counter() - t1
    return bm25_df, ce_df, t1 - t0, t_ce


def tampilkan_daftar(hasil: pd.DataFrame, top_n: int, kolom_rank: str, kolom_skor: str, label_skor: str, tunjuk_perubahan: bool = False):
    for _, r in hasil.head(top_n).iterrows():
        rank = int(r[kolom_rank])
        penanda = ""
        if tunjuk_perubahan:
            d = int(r["rank_bm25"]) - rank
            penanda = f"  ▲{d}" if d > 0 else (f"  ▼{-d}" if d < 0 else "  =")
        st.markdown(f"**{rank}. {aman(r['judul'])}**{penanda}")
        url = df["url"].iat[int(r["idx"])] if "url" in df.columns else ""
        sumber = f"[arXiv]({url})" if url else "arXiv (korpus korpusIR)"
        st.caption(f"ID: {r['id']}  ·  {label_skor}: {r[kolom_skor]:.3f}  ·  Sumber: {sumber}")
        with st.expander("Lihat abstrak"):
            st.markdown(aman(r["abstract"]))


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Pengaturan")
path_korpus = st.sidebar.text_input("File korpus", value=cari_file_korpus())
mode = st.sidebar.radio("Mode pencarian", [MODE_MULTI, MODE_BM25, MODE_BANDING])
top_n = st.sidebar.slider("Jumlah hasil ditampilkan (top-k)", 5, 20, 10)
k_kandidat = st.sidebar.select_slider("Kandidat BM25 untuk re-ranking", options=[10, 20, 50, 100], value=cfg.top_k_candidates,
                                      disabled=(mode == MODE_BM25))
with st.sidebar.expander("Parameter BM25"):
    k1 = st.number_input("k1", 0.1, 3.0, cfg.bm25_k1, 0.1)
    b = st.number_input("b", 0.0, 1.0, cfg.bm25_b, 0.05)
st.sidebar.caption(f"Perangkat: {get_device()} · Model: {cfg.ce_model}")

# ----------------------------------------------------------------------------- header
st.title("🔎 Mesin Pencari Artikel Ilmiah")
st.caption("Multi-stage ranking: BM25 menghasilkan kandidat, Cross-Encoder mengurutkan ulang. "
           "Korpus: judul dan abstrak artikel arXiv berbahasa Inggris (dominan fisika dan matematika).")

if not os.path.exists(path_korpus):
    st.error(f"File korpus tidak ditemukan: {path_korpus}. Letakkan korpusIR.csv/.xlsx di folder data/ atau ubah jalurnya di sidebar.")
    st.stop()

try:
    df, retriever, waktu_indeks = muat_bm25(path_korpus, float(k1), float(b))
except Exception as e:
    st.error(f"Gagal memuat korpus: {e}")
    st.stop()

pakai_ce = mode in (MODE_MULTI, MODE_BANDING)
reranker = None
if pakai_ce:
    try:
        reranker = muat_reranker(path_korpus, cfg.ce_model, get_device(), df)
    except Exception as e:
        st.error(f"Gagal memuat model Cross-Encoder: {e}")
        st.info("Pilih mode 'Hanya BM25' untuk tetap mencari tanpa model, atau periksa koneksi internet.")
        st.stop()

# ----------------------------------------------------------------------------- input query
contoh = contoh_query()
pilihan = st.selectbox("Contoh query (opsional)", ["(ketik sendiri)"] + contoh)
with st.form("form_cari"):
    query = st.text_input("Query", value="" if pilihan == "(ketik sendiri)" else pilihan,
                          placeholder="mis. black hole entropy and Hawking radiation")
    kirim = st.form_submit_button("Cari")

if kirim:
    if not query.strip():
        st.warning("Query kosong. Masukkan kata kunci pencarian.")
        st.session_state.pop("query_aktif", None)
    else:
        st.session_state["query_aktif"] = query.strip()

q = st.session_state.get("query_aktif")
if q:
    try:
        bm25_df, ce_df, t_bm25, t_ce = jalankan_pencarian(q, int(k_kandidat), pakai_ce, path_korpus, float(k1), float(b), retriever, reranker)
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dokumen dalam korpus", f"{len(df):,}")
    c2.metric("Waktu BM25", f"{t_bm25 * 1000:.0f} ms")
    c3.metric("Waktu Cross-Encoder", f"{t_ce:.2f} s" if pakai_ce else "tidak dipakai")
    c4.metric("Total", f"{t_bm25 + t_ce:.2f} s")
    st.markdown(f"Hasil untuk query: **{aman(q)}**")

    if mode == MODE_BM25:
        tampilkan_daftar(bm25_df, top_n, "rank", "skor_bm25", "Skor BM25")
    elif mode == MODE_MULTI:
        tampilkan_daftar(ce_df, top_n, "rank_ce", "skor_ce", "Skor Cross-Encoder", tunjuk_perubahan=True)
        st.caption("▲/▼ menunjukkan perubahan posisi dibanding peringkat BM25 (▲ = naik).")
    else:
        kiri, kanan = st.columns(2)
        with kiri:
            st.subheader("BM25")
            tampilkan_daftar(bm25_df, top_n, "rank", "skor_bm25", "Skor BM25")
        with kanan:
            st.subheader("BM25 + Cross-Encoder")
            tampilkan_daftar(ce_df, top_n, "rank_ce", "skor_ce", "Skor Cross-Encoder", tunjuk_perubahan=True)
        st.caption("Skor BM25 dan Cross-Encoder berbeda skala sehingga tidak dapat dibandingkan langsung; "
                   "bandingkan peringkatnya.")

with st.expander("Tentang sistem dan batasannya"):
    st.markdown(
        "- Pencarian dua tahap: BM25 (inverted index) mengambil kandidat, Cross-Encoder `" + cfg.ce_model + "` mengurutkan ulang.\n"
        "- Waktu yang ditampilkan adalah waktu pencarian pertama; query yang sama diambil dari cache.\n"
        "- Korpus berisi sekitar 10.000 artikel dan didominasi fisika dan matematika; query di luar topik itu akan memberi hasil kurang relevan.\n"
        "- Skor adalah indikator urutan, bukan probabilitas relevansi, dan tidak dapat dibandingkan antar query.\n"
        "- Relevansi yang tampil adalah hasil sistem, bukan penilaian manusia.\n"
        "- Korpus sudah dibersihkan: tanpa abstrak kosong atau terlalu pendek, tanpa artikel yang ditarik dari arXiv, "
        "dan tanpa duplikat judul maupun abstrak.")
