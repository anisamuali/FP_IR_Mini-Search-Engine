"""Pooling kandidat dan validasi relevance judgment manual."""
import random

import numpy as np
import pandas as pd

POOL_COLUMNS = ["query_id", "query", "document_id", "judul", "abstract", "relevance"]
VALID_LABELS = {0, 1, 2, 3}


def build_pool(results: dict, queries: pd.DataFrame, df: pd.DataFrame, depth: int = 10, seed: int = 42) -> pd.DataFrame:
    """results: {query_id: hasil pipeline}. Pool = Top-depth BM25 U Top-depth Cross-Encoder, tanpa duplikasi ID."""
    rng = random.Random(seed)
    idx = df.set_index("id")
    rows = []
    for qid, q in zip(queries["query_id"], queries["query"]):
        h = results[qid]
        ids = list(dict.fromkeys(list(h["bm25"]["id"].head(depth)) + list(h["rerank"]["id"].head(depth))))
        rng.shuffle(ids)                       # urutan diacak agar penilai tidak melihat peringkat sistem
        for d in ids:
            rows.append({"query_id": qid, "query": q, "document_id": d, "judul": idx.at[d, "judul_bersih"],
                         "abstract": idx.at[d, "abstract_bersih"], "relevance": np.nan})
    return pd.DataFrame(rows)


def export_pool_excel(pool: pd.DataFrame, path: str) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    petunjuk = pd.DataFrame({"Nilai": [0, 1, 2, 3], "Keterangan": ["Tidak relevan", "Relevansi rendah", "Relevan", "Sangat relevan"]})
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pool.to_excel(w, sheet_name="pooling", index=False)
        petunjuk.to_excel(w, sheet_name="petunjuk", index=False)
        ws = w.sheets["pooling"]
        for col, width in zip("ABCDEF", [10, 40, 13, 50, 100, 11]):
            ws.column_dimensions[col].width = width
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7")
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="whole", operator="between", formula1="0", formula2="3", allow_blank=True,
                            showErrorMessage=True, error="Isi dengan 0, 1, 2, atau 3.")
        ws.add_data_validation(dv); dv.add(f"F2:F{len(pool) + 1}")
        ws.freeze_panes = "A2"


def load_judgments(path: str, pool: pd.DataFrame):
    """Mengembalikan (valid, pesan, dataframe_bersih). Pencocokan memakai pool yang tersimpan di disk."""
    if path.lower().endswith(".csv"):
        data = pd.read_csv(path, dtype={"query_id": str, "document_id": str})
    else:
        data = pd.read_excel(path, sheet_name=0, dtype={"query_id": str, "document_id": str})
    miss = [c for c in POOL_COLUMNS if c not in data.columns]
    if miss:
        return False, [f"Kolom tidak lengkap: {miss}"], None
    d = data[POOL_COLUMNS].copy()
    d["query_id"] = d["query_id"].astype(str).str.strip()
    d["document_id"] = d["document_id"].astype(str).str.strip()
    num = pd.to_numeric(d["relevance"], errors="coerce")
    msgs = []
    if d["relevance"].isna().any():
        msgs.append(f"{int(d['relevance'].isna().sum())} sel relevance masih kosong.")
    if (num.isna() & d["relevance"].notna()).any():
        msgs.append("Ada sel relevance bukan angka.")
    if (num.notna() & ~num.isin(VALID_LABELS)).any():
        msgs.append("Ada nilai relevance di luar 0-3.")
    if d.duplicated(["query_id", "document_id"]).any():
        msgs.append("Ada pasangan (query_id, document_id) ganda.")
    kp = set(zip(pool["query_id"], pool["document_id"])); kf = set(zip(d["query_id"], d["document_id"]))
    if kp - kf: msgs.append(f"{len(kp - kf)} pasangan pooling tidak ada di file.")
    if kf - kp: msgs.append(f"{len(kf - kp)} pasangan di file tidak ada di pooling.")
    if msgs:
        return False, msgs, None
    d["relevance"] = num.astype(int)
    return True, [], d


def to_rel_map(judgments: pd.DataFrame) -> dict:
    return {q: dict(zip(g["document_id"], g["relevance"])) for q, g in judgments.groupby("query_id")}
