# Mesin Pencari Artikel Ilmiah dengan Multi-stage Ranking (BM25 + Cross-Encoder)

Final Project mata kuliah **Information Retrieval** — S1 Informatika, UPN "Veteran" Jawa Timur. Kelompok 11.

Sistem mencari artikel ilmiah arXiv (judul + abstrak) dalam dua tahap:

1. **First-stage — BM25** di atas *inverted index* buatan sendiri mengambil 100 kandidat teratas.
2. **Second-stage — Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) membaca pasangan (query, dokumen)
   dan mengurutkan ulang 100 kandidat tersebut.

Kedua tahap dibandingkan pada 20 query dan relevance judgment yang sama, lalu dianalisis peningkatan
efektivitasnya terhadap tambahan biaya komputasi.

## Ringkasan hasil

| Metrik (20 query) | BM25 | BM25 + Cross-Encoder | Selisih | Uji signifikansi (α = 0,05) |
|---|---|---|---|---|
| Precision@10 | 0,735 | 0,820 | +0,085 | signifikan (paired t-test, p = 0,005) |
| MAP (AP@10) | 0,652 | 0,751 | +0,099 | signifikan (paired t-test, p = 0,014) |
| MRR@10 | 1,000 | 1,000 | 0 | tidak ada perbedaan (dokumen #1 kedua metode selalu relevan) |
| nDCG@10 | 0,781 | 0,891 | +0,110 | signifikan (paired t-test, p = 0,008) |

nDCG@10 naik pada 16 dari 20 query dan turun pada 4 query (terbesar Q04, −0,354). Korelasi Spearman antara
label manual dan skor pada pool: Cross-Encoder 0,52, BM25 0,22.

Biaya (CPU laptop, `hasil/tradeoff_efisiensi.csv`): BM25 ±11 ms per query; BM25 + Cross-Encoder (100 kandidat)
±4,66 detik per query, hampir seluruhnya untuk re-ranking. Model 87 MB, dimuat ±20 detik, menambah memori proses
±280 MB. Sebagai pembanding, pada GPU NVIDIA T4 (Google Colab) pipeline yang sama butuh ±0,31 detik per query
dengan efektivitas identik. Rincian di `hasil/`, grafik di `hasil/gambar/`.

## Anggota dan pembagian tugas

| Nama | NIM | Peran | Rincian tugas |
|---|---|---|---|
| Anisa Nur Azizah | 24081010238 | Perancang arsitektur, pengembang pipeline IR, penguji & evaluator | Pengumpulan dan validasi korpus; EDA; praproses teks; inverted index dan baseline BM25; re-ranking Cross-Encoder dan pipeline multi-stage; pooling relevance judgment; evaluasi (P@10, MAP, MRR, nDCG@10); uji signifikansi; error analysis; analisis sensitivitas parameter dan trade-off efisiensi; unit test; refaktor ke kode modular |
| Aisha Nurmahia Arsanti | 24081010178 | Pengembang antarmuka | Pengembang antarmuka Streamlit (`app.py`), penyusun ulang laporan, dan validator data laporan |
| Stefani Nissi Nababan | 24081010114 | Penulis laporan | Penyusunan laporan proyek kelompok |

## Struktur repositori

```
FP_IR_Mini Search Engine/
├── README.md
├── requirements.txt
├── app.py                    antarmuka pencarian (Streamlit)
├── .streamlit/               tema tampilan streamlit
│   └── config.toml           
├── data/
│   ├── README.md             sumber, lisensi, dan cara menyiapkan korpus
│   ├── korpusIR.xlsx         korpus 10.000 dokumen bersih (id, judul, abstract)
│   ├── laporan_pembersihan_korpus.csv   jumlah dokumen yang dibuang per tahap
│   └── queries.csv           20 query uji (query_id, query)
├── notebooks/
│   └── run_colab.ipynb       menjalankan seluruh skrip di Google Colab (GPU)
├── src/                      kode modular
│   ├── config.py             seluruh parameter + SEED
│   ├── cleaning.py           aturan pembersihan korpus (artikel ditarik, abstrak tidak valid)
│   ├── data.py               muat & validasi korpus (csv, xlsx, json, jsonl)
│   ├── preprocess.py         praproses BM25 dan normalisasi teks Cross-Encoder
│   ├── inverted_index.py     inverted index (posting list, df, idf) + skor BM25 Okapi
│   ├── retrieval.py          BM25Retriever (first-stage)
│   ├── rerank.py             CrossEncoderReranker (second-stage)
│   ├── pipeline.py           MultiStageSearch (BM25 -> Cross-Encoder)
│   ├── judgments.py          pooling, ekspor Excel, validasi relevance judgment
│   ├── evaluation.py         P@10, AP@10 (MAP), RR@10 (MRR), nDCG@10
│   ├── stats_tests.py        paired t-test dan Wilcoxon signed-rank
│   ├── error_analysis.py     perubahan peringkat vs label manual
│   ├── efficiency.py         latensi dan memori
│   ├── plotting.py           gaya grafik laporan
│   └── results_io.py         simpan/muat hasil pipeline
├── scripts/
│   ├── prepare_corpus.py     pengambilan & pembersihan korpus dari arXiv Dataset (Kaggle)
│   ├── 00_explore_corpus.py  EDA korpus, statistik inverted index, uji indeks
│   ├── 01_run_pipeline.py    pencarian semua query + file pooling
│   ├── 02_evaluate.py        evaluasi, uji signifikansi, error analysis
│   ├── 03_sensitivity.py     justifikasi parameter + trade-off efektivitas vs efisiensi
│   └── 04_figures.py         grafik untuk laporan
├── tests/                    unit test (metrik, inverted index, aturan & proses pembersihan korpus, alur pipeline)
└── hasil/                    keluaran eksperimen (CSV, XLSX, PNG)
```

## Instalasi

Diuji dengan Python 3.13 (kode juga ditulis agar berjalan di Python 3.10 ke atas).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU dipakai otomatis jika tersedia; tanpa GPU program berjalan di CPU (re-ranking lebih lambat).
Saat pertama kali dijalankan, model Cross-Encoder (±90 MB) diunduh dari Hugging Face, jadi perlu internet.

## Cara menjalankan

Semua perintah dijalankan dari folder proyek. Korpus sudah tersedia di `data/korpusIR.xlsx`; cara membuatnya ulang
dari dataset Kaggle ada di [`data/README.md`](data/README.md) (`scripts/prepare_corpus.py`).

| Langkah | Perintah | Butuh model? | Keluaran utama |
|---|---|---|---|
| 0. Eksplorasi korpus & indeks | `python scripts/00_explore_corpus.py` | tidak | `hasil/eksplorasi/`, grafik panjang teks & Zipf |
| 1. Pencarian + pooling | `python scripts/01_run_pipeline.py` | ya | `hasil_pipeline_top100.csv`, `relevance_judgment_pooling.xlsx` |
| Penilaian manual | isi kolom `relevance` (0–3) di `relevance_judgment_pooling.xlsx`, simpan sebagai `relevance_judgment_terisi.xlsx` | – | – |
| 2. Evaluasi | `python scripts/02_evaluate.py --judgment hasil/relevance_judgment_terisi.xlsx` | tidak | metrik, uji signifikansi, `hasil/error_analysis/` |
| 3. Sensitivitas & trade-off | `python scripts/03_sensitivity.py --judgment hasil/relevance_judgment_terisi.xlsx` | ya | `sensitivitas_*.csv`, `tradeoff_efisiensi.csv`, `panjang_token.csv` |
| 4. Grafik laporan | `python scripts/04_figures.py` | tidak | `hasil/gambar/*.png` |
| Unit test | `python -m unittest discover -s tests` | tidak | – |

> Setelah relevance judgment terisi, **jangan jalankan ulang langkah 1**: judgment dicocokkan dengan
> `hasil/pool.csv`, dan pool baru berarti penilaian manual harus diulang. Hal yang sama berlaku jika korpus
> atau `queries.csv` diubah. Langkah 3 bisa dijalankan dengan `--skip-model` untuk grid BM25 saja.

Alternatif tanpa instalasi lokal: buka `notebooks/run_colab.ipynb` di Google Colab (runtime GPU) yang menjalankan
langkah 0–4 di atas secara berurutan, termasuk unduh/unggah file relevance judgment.

### Antarmuka pencarian

```bash
streamlit run app.py
```

Browser terbuka di `http://localhost:8501`. Fitur: tiga mode (BM25, BM25 + Cross-Encoder, perbandingan
berdampingan), jumlah hasil top-k, jumlah kandidat BM25, parameter k1/b, skor, ID, dan sumber dokumen,
abstrak yang dapat dibuka, penanda perubahan peringkat (▲/▼), serta waktu setiap tahap.
Mode "Hanya BM25" tidak membutuhkan model.

## Arsitektur

**Indexing pipeline** (sekali, saat program dimulai):
korpus → validasi kolom & ID → gabung `judul + ". " + abstrak` → praproses BM25 (lowercase, buang `$ \ { }`,
tokenisasi alfanumerik, buang stopword, tanpa stemming) → inverted index (posting list `term → [(dok, tf)]`,
df, idf, panjang dokumen). Statistik: 10.000 dokumen, 32.239 term, 619.691 posting.

**Query pipeline** (setiap pencarian):
query → praproses yang sama → skor BM25 dari posting list term query → Top-100 kandidat →
Cross-Encoder menilai 100 pasangan (query, teks asli dokumen) → urutkan ulang → tampilkan Top-k.

Skor BM25 dari inverted index identik dengan pustaka `rank_bm25` (selisih maksimum 0 pada 20 query; diuji di
`tests/test_inverted_index.py` dan `scripts/00_explore_corpus.py`), tetapi sekitar 3× lebih cepat (`hasil/eksplorasi/uji_indeks.csv`) karena hanya
dokumen yang memuat term query yang dihitung.

## Parameter dan justifikasinya

Semua parameter ada di `src/config.py`.

| Parameter | Nilai | Dasar |
|---|---|---|
| BM25 `k1`, `b` | 1,5; 0,75 | Nilai standar BM25 Okapi, dipertahankan agar tidak menyetel parameter pada data uji. Kepekaannya diuji pada grid k1 ∈ {0,9; 1,2; 1,5; 1,8; 2,0} × b ∈ {0,5; 0,75; 0,9} (`sensitivitas_bm25_grid.csv`): b = 0,75 terbaik untuk setiap k1; seluruh grid berada pada nDCG@10 0,759–0,788. Nilai terbaik (0,788 pada k1 = 1,2) hanya +0,008 dari default dan dihitung dengan `judged_frac` 0,98 (sebagian dokumen Top-10 belum dinilai), sehingga default dipertahankan. |
| Kandidat first-stage | 100 | `sensitivitas_k_kandidat.csv`: nDCG@10 naik 0,805 → 0,831 → 0,878 → 0,891 untuk k = 10/20/50/100, sedangkan latensi naik hampir linear (0,57 → 1,17 → 2,57 → 4,66 dtk per query di CPU; 0,04 → 0,31 dtk di GPU T4). k = 100 memberi efektivitas tertinggi; k = 50 alternatif hemat (−0,013 nDCG@10 dengan ±55 % latensi). |
| `max_length` Cross-Encoder | 512 | Batas maksimum model. `panjang_token.csv`: pasangan (query, dokumen) bermedian 187 token, persentil-95 394 token; hanya 0,45 % yang melebihi 512 dan terpotong. |
| Model re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder ringan (6 layer, 22,7 juta parameter) yang dilatih pada MS MARCO passage ranking; cukup cepat untuk CPU/Colab dan bahasa korpus serta query sama (Inggris). |
| Ambang relevan biner | label ≥ 2 | Skala 0–3; label 2 ("relevan") dan 3 ("sangat relevan") dihitung relevan untuk P@10, MAP, MRR. nDCG memakai label bertingkat. |
| Seed | 42 | Dipakai untuk pengacakan urutan pool dan sampel uji, sehingga hasil dapat diulang. |

## Protokol evaluasi dan batasannya

- 20 query uji; pool = Top-10 BM25 ∪ Top-10 Cross-Encoder (279 pasangan, 11–17 per query), urutan diacak sebelum
  dinilai manual dengan label 0–3. Sebaran label: 0 = 11, 1 = 60, 2 = 90, 3 = 118 (74 % relevan, label ≥ 2).
- **MAP dihitung sebagai AP@10**: hanya Top-10 yang dipool; penyebut AP = jumlah dokumen relevan dalam pool.
- nDCG@10 memakai gain `2^rel − 1`; ideal DCG dari dokumen terbaik dalam pool.
- Uji signifikansi berpasangan per query: Shapiro-Wilk menentukan paired t-test (normal) atau Wilcoxon.
- Pada analisis sensitivitas, dokumen di luar pool dianggap tidak relevan; kolom `judged_frac` melaporkan porsi
  Top-10 yang benar-benar dinilai. Ini uji kepekaan, bukan tuning pada data uji.
- Dokumen relevan di luar Top-100 BM25 tidak dapat ditemukan Cross-Encoder maupun dideteksi dari pool.

## Sumber data dan lisensi

10.000 dokumen pertama yang lolos pembersihan dari [arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv)
(Cornell University, Kaggle), hanya kolom judul dan abstrak: tanpa abstrak kosong/ditarik/terlalu pendek dan tanpa
duplikat judul maupun abstrak. Metadata dataset berlisensi CC0 1.0 (domain publik). Rincian: lihat
[`data/README.md`](data/README.md).

## Model, pustaka, dan alat bantu AI

- Model: [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) (Hugging Face, lisensi Apache-2.0).
- Pustaka: pandas, NumPy, SciPy, rank_bm25 (verifikasi), Sentence-Transformers, PyTorch, Streamlit, Matplotlib, openpyxl — lihat `requirements.txt`.
- Alat bantu AI: Claude (Anthropic) dipakai untuk merefaktor kode notebook menjadi modul Python, menyusun skrip, unit test, dan dokumentasi repositori. Seluruh hasil diperiksa dan dijalankan ulang oleh kelompok; relevance judgment dinilai manual, bukan oleh AI.
