# Data

## Korpus — `korpusIR.xlsx`

10.000 artikel ilmiah arXiv berbahasa Inggris (dominan fisika, astrofisika, dan matematika), sudah dibersihkan.

| Kolom | Keterangan |
|---|---|
| `id` | ID dokumen internal (`DOC00001`–`DOC10000`, unik, dibaca sebagai teks) |
| `judul` | Judul artikel |
| `abstract` | Abstrak artikel |
| `arxiv_id` / `url` | *Opsional.* Terisi jika korpus dibuat dari berkas JSON asli Kaggle; antarmuka lalu menampilkan tautan arXiv |

Format lain (`.csv`, `.json`, `.jsonl`) juga didukung; ubah `corpus_path` di `src/config.py` atau gunakan `--corpus`.

## Sumber, cara pengambilan, dan lisensi

- **Sumber:** [arXiv Dataset — Cornell University](https://www.kaggle.com/datasets/Cornell-University/arxiv) di Kaggle.
  Berkas yang dipakai, `korpusIRE.csv`, berisi 86.657 baris turunan dataset tersebut dengan kolom `title` dan
  `abstract`.
- **Cara pengambilan:** dataset diunduh langsung dari Kaggle (tanpa crawling), lalu dibersihkan dan dipotong
  dengan `scripts/prepare_corpus.py`:
  ```bash
  python scripts/prepare_corpus.py --source data/korpusIRE.csv
  ```
  Skrip juga menerima berkas asli `arxiv-metadata-oai-snapshot.json`; dalam hal itu `arxiv_id` dan `kategori`
  ikut disimpan. Berkas sumber tidak di-commit karena besar (±75 MB); unduh dari Kaggle dan letakkan di `data/`.
- **Tanggal akses:** **18 November 2026**
- **Lisensi:** metadata arXiv Dataset di Kaggle berlisensi **CC0 1.0 (Public Domain)**. Isi artikel tetap milik
  penulisnya; korpus hanya memuat judul dan abstrak untuk keperluan pendidikan.
- **Data pribadi:** nama penulis, submitter, dan email tidak diambil. Korpus hanya berisi judul dan abstrak.

## Pembersihan

Urutan asli berkas dipertahankan (tanpa pengacakan). Tahapan dan jumlahnya (`laporan_pembersihan_korpus.csv`):

| Tahap | Dibuang | Tersisa |
|---|---|---|
| Data sumber | – | 86.657 |
| Judul atau abstrak kosong | 0 | 86.657 |
| Artikel ditarik (abstrak berupa pemberitahuan *withdrawn*/*retracted*) | 256 | 86.401 |
| Abstrak < 20 kata atau berisi "no abstract" (bukan abstrak sungguhan) | 943 | 85.458 |
| Duplikat judul (tanpa membedakan huruf besar/kecil; simpan yang pertama) | 67 | 85.391 |
| Duplikat abstrak (simpan yang pertama) | 45 | 85.346 |
| **Diambil 10.000 dokumen pertama** | – | **10.000** |

Batas 20 kata dipilih karena abstrak di bawahnya umumnya bukan abstrak sungguhan (mis. "Comment on …",
"Reply to the comment of …", "There is no abstract for this review article."), sedangkan abstrak matematika
yang singkat tetapi bermakna biasanya tetap lolos. Ukuran korpus 10.000 sesuai saran panduan (sekitar 1.000–10.000).

## Karakteristik korpus akhir

Dari `scripts/00_explore_corpus.py` (lihat `hasil/eksplorasi/`):

- 10.000 dokumen; tidak ada judul/abstrak kosong, artikel ditarik, maupun duplikat judul atau abstrak.
- Judul: median 9 kata (maks 37). Abstrak: median 109 kata (20–314).
- 2.355 dokumen memuat notasi LaTeX (`$...$`); simbol pembungkusnya dibuang pada praproses BM25, tetapi teks
  asli tetap dipakai untuk Cross-Encoder dan tampilan.
- Pada berkas sumber, koma di dalam teks sudah diganti titik koma (`;`) dan garis miring terbalik LaTeX tertulis
  ganda (`\\`). Hal ini dibiarkan apa adanya: tanda baca dibuang pada praproses BM25 dan hanya sedikit
  memengaruhi Cross-Encoder.
- **Bias pengambilan:** karena yang diambil adalah dokumen pertama, korpus didominasi artikel lama (awal ID arXiv,
  sekitar 2007) dan bidang fisika/matematika, bukan sampel acak dari seluruh arXiv.

## Query uji — `queries.csv`

20 query (`query_id`, `query`) berbahasa Inggris, dipilih dari topik yang muncul di korpus (fisika, astrofisika,
matematika). Jangan diubah setelah relevance judgment dibuat, karena penilaian manual terikat pada pasangan
(query, dokumen) di `hasil/pool.csv`.
