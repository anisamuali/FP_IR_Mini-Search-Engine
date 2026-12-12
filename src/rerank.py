"""Second-stage re-ranking: Cross-Encoder."""
import numpy as np
import pandas as pd


class CrossEncoderReranker:
    def __init__(self, df: pd.DataFrame, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str = "cpu", max_length: int = 512, batch_size: int = 32, model=None):
        self.df = df
        self.batch_size = batch_size
        if model is None:                      # model dapat disuntik (mis. untuk pengujian)
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.model = model

    def rerank(self, query: str, candidates: pd.DataFrame) -> pd.DataFrame:
        texts = self.df["teks_dokumen"].to_numpy()[candidates["idx"].to_numpy()]
        pairs = [(query, t) for t in texts]
        scores = np.asarray(self.model.predict(pairs, batch_size=self.batch_size,
                                               show_progress_bar=False)).reshape(-1)
        out = candidates.rename(columns={"rank": "rank_bm25"}).drop(columns=["skor_ce", "rank_ce"], errors="ignore")
        out["skor_ce"] = scores
        out = out.sort_values("skor_ce", ascending=False, kind="mergesort").reset_index(drop=True)
        out.insert(0, "rank_ce", np.arange(1, len(out) + 1))
        return out
