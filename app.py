"""Antarmuka pencarian (Streamlit) untuk Mesin Pencari Artikel Ilmiah dengan Multi-stage Ranking.

Jalankan dari folder proyek:  streamlit run app.py
"""
import html
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.config import SEED, Config
from src.data import load_corpus
from src.rerank import CrossEncoderReranker
from src.retrieval import BM25Retriever
from src.utils import get_device, set_seed

cfg = Config()
MODE_MULTI = "BM25 + Cross-Encoder"
MODE_BM25 = "BM25"
MODE_BANDING = "Bandingkan keduanya"

st.set_page_config(page_title="Mesin Pencari Artikel Ilmiah", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------------------- tampilan (liquid glass pastel)
CSS = """
<style>
:root{--teks:#2b3a55;--redup:#6a7a96;--biru:#a9cdf5;--biru-muda:#c9e0fb;--biru-tua:#244a7a;--pink:#fbd3e1;
--kaca:linear-gradient(145deg,rgba(255,255,255,.94),rgba(246,250,255,.82));
--kaca-pink:linear-gradient(145deg,rgba(255,244,248,.97),rgba(255,250,252,.85));
--garis:1px solid rgba(255,255,255,.85);--bayang:0 4px 14px rgba(120,150,200,.16),inset 0 1px 0 rgba(255,255,255,.95);
--pegas:cubic-bezier(.3,.7,.4,1.2)}
.stApp{background:radial-gradient(900px 520px at -5% -8%,#d4e6fb 0%,transparent 60%),
radial-gradient(800px 520px at 105% 35%,#e9edfb 0%,transparent 60%),
radial-gradient(900px 560px at 40% 108%,#fbdce8 0%,transparent 60%),linear-gradient(135deg,#f9fbff,#edf4fc 50%,#fdf1f6);color:var(--teks)}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2rem;max-width:1400px}
h1,h2,h3,h4,p,label,span,li{color:var(--teks)}

/* sidebar */
[data-testid="stSidebar"],[data-testid="stSidebar"]>div:first-child{background:transparent!important}
[data-testid="stSidebar"]{background:var(--kaca)!important;border-right:var(--garis);box-shadow:var(--bayang)}
[data-testid="stSidebar"] h2{font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:var(--redup)}

/* kartu kaca umum */
.kaca,[data-testid="stMetric"],[data-testid="stExpander"],[data-testid="stForm"]{background:var(--kaca);
border:var(--garis)!important;border-radius:24px!important;box-shadow:var(--bayang)}
[data-testid="stMetric"]{padding:14px 18px}
[data-testid="stMetric"]:nth-of-type(even){background:var(--kaca-pink)}
[data-testid="stMetricLabel"] p{font-size:.78rem;color:var(--redup);font-weight:600}
[data-testid="stMetricValue"]{font-size:1.6rem;letter-spacing:-.02em}
[data-testid="stExpander"] summary{border-radius:20px;font-weight:600}
[data-testid="stExpander"] summary:hover{background:rgba(201,224,251,.35)}
[data-testid="stForm"]{padding:18px 22px}

[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stExpander"]{background:rgba(255,255,255,.45);box-shadow:none;border-radius:16px!important}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:rgba(255,255,255,.5)}

/* header */
.kepala{padding:22px 28px;margin-bottom:16px}
.kepala h1{font-size:1.9rem;letter-spacing:-.02em;margin:0 0 6px;padding:0}
.kepala p{font-size:.92rem;color:var(--redup);margin:0;line-height:1.5}

/* input */
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="base-input"]{background:rgba(255,255,255,.6)!important;border-radius:999px!important;
border:1px solid rgba(255,255,255,.9)!important;box-shadow:inset 0 1px 3px rgba(100,130,190,.14)}
[data-baseweb="input"] input,[data-baseweb="base-input"] input{border-radius:999px;color:var(--teks)}
[data-testid="stNumberInput"] [data-baseweb="input"]{border-radius:16px!important}

/* tombol push (liquid glass) */
.stButton>button,.stFormSubmitButton>button,[data-testid="stBaseButton-secondaryFormSubmit"]{
border-radius:999px;border:var(--garis);padding:.6rem 2.2rem;font-weight:700;color:var(--biru-tua);
background:linear-gradient(180deg,#d6e8fc,var(--biru));
box-shadow:0 8px 18px rgba(120,170,230,.45),inset 0 1.5px 0 rgba(255,255,255,.9),inset 0 -2px 6px rgba(100,150,220,.25);
transition:transform .16s var(--pegas),box-shadow .16s ease,filter .16s ease}
.stButton>button:hover,.stFormSubmitButton>button:hover{transform:translateY(-2px);color:var(--biru-tua);border:var(--garis);
box-shadow:0 12px 24px rgba(120,170,230,.5),inset 0 1.5px 0 rgba(255,255,255,.95)}
.stButton>button:active,.stFormSubmitButton>button:active{transform:translateY(2px) scale(.96);filter:brightness(.97);color:var(--biru-tua);
box-shadow:0 2px 6px rgba(120,170,230,.4),inset 0 2px 6px rgba(80,130,200,.3)}
.stButton>button:focus,.stFormSubmitButton>button:focus{color:var(--biru-tua);border:var(--garis);box-shadow:0 0 0 3px rgba(106,165,232,.35)}

/* pilihan mode (radio) */
div[role="radiogroup"]{gap:8px}
[data-testid="stRadioGroup"]>div{width:100%}
label[data-baseweb="radio"],label[data-testid="stRadioOption"]{padding:10px 16px;border-radius:999px;background:rgba(255,255,255,.75);border:var(--garis);box-shadow:0 2px 8px rgba(120,150,200,.12);
transition:transform .16s var(--pegas),box-shadow .16s ease,background .16s ease;cursor:pointer;width:100%;box-sizing:border-box;margin:0}
label[data-baseweb="radio"]:hover,label[data-testid="stRadioOption"]:hover{transform:translateY(-1.5px);box-shadow:0 6px 14px rgba(120,170,230,.3)}
label[data-baseweb="radio"]:active,label[data-testid="stRadioOption"]:active{transform:translateY(1px) scale(.97);box-shadow:inset 0 2px 5px rgba(80,130,200,.25)}
label[data-baseweb="radio"]:has(input:checked),label[data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(180deg,var(--biru-muda),var(--biru));
box-shadow:0 5px 14px rgba(120,170,230,.4),inset 0 1px 0 rgba(255,255,255,.85)}
label[data-baseweb="radio"]:has(input:checked) p,label[data-testid="stRadioOption"][data-selected="true"] p{color:var(--biru-tua);font-weight:700}

/* kontrol segmen (kandidat) */
[data-testid="stButtonGroup"]{gap:8px}
[data-testid="stButtonGroup"] button{border-radius:999px!important;background:rgba(255,255,255,.75);border:var(--garis);color:var(--teks);
transition:transform .16s var(--pegas),box-shadow .16s ease}
[data-testid="stButtonGroup"] button:hover{transform:translateY(-1.5px);box-shadow:0 6px 14px rgba(120,170,230,.3)}
[data-testid="stButtonGroup"] button:active{transform:translateY(1px) scale(.96);box-shadow:inset 0 2px 5px rgba(80,130,200,.25)}
[data-testid="stButtonGroup"] button[data-testid*="Active"],[data-testid="stButtonGroup"] button[aria-checked="true"],[data-testid="stButtonGroup"] button[aria-pressed="true"]{
background:linear-gradient(180deg,var(--biru-muda),var(--biru))!important;color:var(--biru-tua)!important;font-weight:700;box-shadow:0 4px 12px rgba(120,170,230,.4)}

[data-testid="stButtonGroup"] button:disabled{opacity:.4;cursor:not-allowed;transform:none!important;box-shadow:none!important}
[data-testid="stButtonGroup"] button:disabled:hover,[data-testid="stButtonGroup"] button:disabled:active{transform:none!important;box-shadow:none!important}

/* slider */
[data-testid="stSlider"] [role="slider"]{width:30px;height:22px;border-radius:999px;background:linear-gradient(180deg,#fff,#eef3ff);
box-shadow:0 3px 8px rgba(40,60,120,.35),inset 0 1px 0 #fff;border:none;transition:transform .16s var(--pegas)}
[data-testid="stSlider"] [role="slider"]:active{transform:scale(1.18)}
[data-testid="stSlider"] [data-testid="stThumbValue"]{color:#4f86c6;font-weight:700}

/* kartu hasil: sejajar dalam satu baris */
[data-testid="stHorizontalBlock"]{align-items:stretch}
[data-testid="stColumn"]{display:flex;flex-direction:column}
[data-testid="stColumn"]>[data-testid="stVerticalBlock"],[data-testid="stColumn"]>div>[data-testid="stVerticalBlock"]{flex:1}
[data-testid="stColumn"] [data-testid="stElementContainer"]:has([data-testid="stVerticalBlockBorderWrapper"] .hasil),
[data-testid="stColumn"] [data-testid="stVerticalBlock"]>[data-testid="stElementContainer"]:has(.hasil){flex:1}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hasil){height:100%}
[data-testid="stLayoutWrapper"]:has(>[data-testid="stVerticalBlock"]>[data-testid="stElementContainer"] .hasil){flex:1;align-items:stretch}
[data-testid="stVerticalBlock"]:has(>[data-testid="stElementContainer"] .hasil){flex:1}
/* kartu hasil */
[data-testid="stVerticalBlockBorderWrapper"]:has(.hasil),[data-testid="stVerticalBlock"]:has(>[data-testid="stElementContainer"] .hasil){background:var(--kaca);padding:6px 8px;
border:var(--garis)!important;border-radius:22px!important;box-shadow:var(--bayang);margin-bottom:6px;
transition:transform .16s var(--pegas),box-shadow .16s ease}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hasil-ce),[data-testid="stVerticalBlock"]:has(>[data-testid="stElementContainer"] .hasil-ce){background:var(--kaca-pink)}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hasil):hover,[data-testid="stVerticalBlock"]:has(>[data-testid="stElementContainer"] .hasil):hover{transform:translateY(-3px);box-shadow:0 14px 30px rgba(120,150,200,.26),inset 0 1px 0 #fff}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hasil):active,[data-testid="stVerticalBlock"]:has(>[data-testid="stElementContainer"] .hasil):active{transform:translateY(1px) scale(.988)}
.judul{display:flex;gap:10px;font-weight:700;font-size:.98rem;line-height:1.35}
.nomor{min-width:28px;height:28px;border-radius:50%;background:linear-gradient(180deg,#fff,#e8efff);box-shadow:0 2px 6px rgba(40,60,120,.25);
font-size:.78rem;display:flex;align-items:center;justify-content:center;color:#4f86c6;flex:none}
.meta{font-size:.78rem;color:var(--redup);margin:6px 0 0 38px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.meta a{color:#4f86c6;text-decoration:none;font-weight:600}
.naik,.turun,.tetap{padding:1px 9px;border-radius:999px;font-weight:700;font-size:.72rem}
.naik{background:rgba(190,230,208,.6);color:#2f7a52;border:1px solid rgba(160,214,186,.9)}
.turun{background:rgba(251,208,222,.7);color:#b0476a;border:1px solid rgba(245,180,200,.95)}
.tetap{background:rgba(120,130,160,.16);color:#55658a}
.sub{font-size:1.05rem;font-weight:700;margin:4px 6px 10px}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important}}
[data-testid="stTextInput"] input:disabled{-webkit-text-fill-color:#2b3a55;opacity:1;cursor:not-allowed}
[data-testid="InputInstructions"]{display:none}
/* tanda silang kecil di dalam kolom Query (digambar dengan CSS agar selalu tepat di tengah, tidak bergantung font) */
[data-testid="stForm"]{position:relative}
.st-key-tombol_batal{position:absolute;top:52px;right:30px;width:auto!important;z-index:5}
.st-key-tombol_batal button{position:relative;min-height:0!important;width:28px;height:28px;padding:0!important;border-radius:50%!important;
  background:transparent!important;border:none!important;box-shadow:none!important}
.st-key-tombol_batal button *{font-size:0!important;color:transparent!important}
.st-key-tombol_batal button::before,.st-key-tombol_batal button::after{content:"";position:absolute;left:50%;top:50%;width:12px;height:1.6px;
  margin:-.8px 0 0 -6px;background:#5d6f93;border-radius:1px;transition:background .15s}
.st-key-tombol_batal button::before{transform:rotate(45deg)}
.st-key-tombol_batal button::after{transform:rotate(-45deg)}
.st-key-tombol_batal button:hover{background:rgba(120,170,230,.18)!important;transform:none}
.st-key-tombol_batal button:hover::before,.st-key-tombol_batal button:hover::after{background:var(--biru-tua)}
.st-key-tombol_batal button:active{transform:scale(.88)}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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


def h(teks) -> str:
    """Escape untuk HTML (judul arXiv dapat memuat LaTeX/karakter khusus)."""
    return html.escape(str(teks), quote=True).replace("$", "&#36;")


def tampilkan_satu(r, kolom_rank: str, kolom_skor: str, label_skor: str, tunjuk_perubahan: bool = False):
    kelas = "hasil hasil-ce" if tunjuk_perubahan else "hasil"
    rank = int(r[kolom_rank])
    penanda = ""
    if tunjuk_perubahan:
        d = int(r["rank_bm25"]) - rank
        penanda = (f'<span class="naik">▲ {d}</span>' if d > 0
                   else f'<span class="turun">▼ {-d}</span>' if d < 0 else '<span class="tetap">=</span>')
    url = df["url"].iat[int(r["idx"])] if "url" in df.columns else ""
    sumber = f'<a href="{h(url)}" target="_blank" rel="noopener">arXiv</a>' if url else "arXiv (korpus korpusIR)"
    with st.container(border=True):
        st.markdown(
            f'<span class="{kelas}"></span><div class="judul"><span class="nomor">{rank}</span><span>{h(r["judul"])}</span></div>'
            f'<div class="meta"><span>ID: {h(r["id"])}</span><span>{label_skor}: {r[kolom_skor]:.3f}</span>'
            f'<span>Sumber: {sumber}</span>{penanda}</div>',
            unsafe_allow_html=True)
        with st.expander("Lihat abstrak"):
            st.markdown(aman(r["abstract"]))


def tampilkan_daftar(hasil: pd.DataFrame, top_n: int, kolom_rank: str, kolom_skor: str, label_skor: str, tunjuk_perubahan: bool = False):
    for _, r in hasil.head(top_n).iterrows():
        tampilkan_satu(r, kolom_rank, kolom_skor, label_skor, tunjuk_perubahan)


def tampilkan_berdampingan(ce_df: pd.DataFrame, top_n: int):
    """Satu baris = satu dokumen: kiri peringkat/skor BM25, kanan peringkat/skor setelah Cross-Encoder."""
    kiri, kanan = st.columns(2)
    kiri.markdown('<div class="sub">BM25 (peringkat awal)</div>', unsafe_allow_html=True)
    kanan.markdown('<div class="sub">BM25 + Cross-Encoder (peringkat akhir)</div>', unsafe_allow_html=True)

    def baris(r):
        r_bm25 = r.copy()
        r_bm25["rank"] = r["rank_bm25"]
        k, c = st.columns(2)
        with k:
            tampilkan_satu(r_bm25, "rank", "skor_bm25", "Skor BM25")
        with c:
            tampilkan_satu(r, "rank_ce", "skor_ce", "Skor Cross-Encoder", tunjuk_perubahan=True)

    for _, r in ce_df.head(top_n).iterrows():
        baris(r)
    # dokumen yang semula masuk Top-k BM25 tetapi tersingkir dari Top-k oleh Cross-Encoder
    tersingkir = ce_df[(ce_df["rank_bm25"] <= top_n) & (ce_df["rank_ce"] > top_n)].sort_values("rank_bm25")
    if len(tersingkir):
        st.markdown(f'<div class="sub">Tersingkir dari Top-{top_n} oleh Cross-Encoder</div>', unsafe_allow_html=True)
        for _, r in tersingkir.iterrows():
            baris(r)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Pengaturan")
path_korpus = st.sidebar.text_input("File korpus", value=cari_file_korpus())
mode = st.sidebar.radio("Mode pencarian", [MODE_BM25, MODE_MULTI, MODE_BANDING])
top_n = st.sidebar.slider("Jumlah hasil ditampilkan (top-k)", 5, 20, 10)
if hasattr(st.sidebar, "segmented_control"):
    st.sidebar.markdown("Kandidat BM25 untuk re-ranking")
    k_kandidat = st.sidebar.segmented_control("Kandidat BM25 untuk re-ranking", [10, 20, 50, 100], default=cfg.top_k_candidates,
                                              disabled=(mode == MODE_BM25), label_visibility="collapsed") or cfg.top_k_candidates
    if mode == MODE_BM25:
        st.sidebar.caption("Tidak dipakai pada mode BM25. Pengaturan ini hanya untuk tahap re-ranking.")
else:  # versi Streamlit lama
    k_kandidat = st.sidebar.select_slider("Kandidat BM25 untuk re-ranking", options=[10, 20, 50, 100], value=cfg.top_k_candidates,
                                          disabled=(mode == MODE_BM25))
with st.sidebar.expander("Parameter BM25"):
    k1 = st.number_input("k1", 0.1, 3.0, cfg.bm25_k1, 0.1)
    b = st.number_input("b", 0.0, 1.0, cfg.bm25_b, 0.05)
st.sidebar.caption(f"Perangkat: {get_device()} · Model: {cfg.ce_model}")

# ----------------------------------------------------------------------------- header
st.markdown(
    '<div class="kaca kepala"><h1>🔎 Mesin Pencari Artikel Ilmiah</h1>'
    "<p>Multi-stage ranking: BM25 menghasilkan kandidat, Cross-Encoder mengurutkan ulang. "
    "Korpus: judul dan abstrak artikel arXiv berbahasa Inggris (dominan fisika dan matematika).</p></div>",
    unsafe_allow_html=True)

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
        st.info("Pilih mode 'BM25' untuk tetap mencari tanpa model, atau periksa koneksi internet.")
        st.stop()

# ----------------------------------------------------------------------------- input query
contoh = contoh_query()
# Dropdown contoh hanya untuk memilih: kolom saringnya dibuat read-only (tidak bisa diketik).
components.html(
    """<script>
    const kunci = () => {
      const doc = window.parent.document;
      doc.querySelectorAll('[data-testid="stSelectbox"] input').forEach(el => {
        el.setAttribute('readonly', 'true'); el.setAttribute('inputmode', 'none');
        el.style.caretColor = 'transparent'; el.style.cursor = 'pointer';
      });
    };
    kunci(); new MutationObserver(kunci).observe(window.parent.document.body, {childList: true, subtree: true});
    </script>""", height=0)
n_reset = st.session_state.setdefault("n_reset", 0)   # naik 1 setiap tombol Batal ditekan -> kolom kembali kosong
pilihan = st.selectbox("Gunakan contoh query uji (tersedia 20 query)", contoh, index=None, key=f"pilihan_{n_reset}",
                       placeholder="Klik untuk memilih query uji, atau kosongkan lalu ketik sendiri di kolom Query")
with st.form("form_cari"):
    # Bila contoh dipilih, kolom terisi otomatis dan terkunci; bila belum, pengguna bebas mengetik.
    query = st.text_input("Query", value=pilihan or "", disabled=pilihan is not None, key=f"query_{n_reset}_{pilihan}",
                          placeholder="mis. black hole entropy and Hawking radiation")
    kirim = st.form_submit_button("Cari")
    batal = st.form_submit_button("✕", key="tombol_batal", help="Hapus query dan hasil pencarian")

if batal:  # bersihkan pilihan, kolom query, dan hasil pencarian
    st.session_state["n_reset"] = n_reset + 1
    st.session_state.pop("query_aktif", None)
    st.rerun()

if kirim:
    if not query.strip():
        st.warning("Query kosong. Masukkan kata kunci pencarian atau pilih salah satu query uji.")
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
        tampilkan_berdampingan(ce_df, top_n)
        st.caption("Setiap baris adalah dokumen yang sama: kiri peringkat dan skor BM25, kanan peringkat dan skor setelah "
                   "Cross-Encoder. Skor kedua sistem berbeda skala sehingga tidak dapat dibandingkan langsung; bandingkan peringkatnya.")