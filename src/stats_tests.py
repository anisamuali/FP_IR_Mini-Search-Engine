"""Uji signifikansi berpasangan (paired t-test dan Wilcoxon) pada skor per query."""
import numpy as np
import pandas as pd
from scipy import stats


def paired_tests(table_a: pd.DataFrame, table_b: pd.DataFrame, metrics, alpha: float = 0.05) -> pd.DataFrame:
    """table_a/b: DataFrame dengan kolom query_id + metrik; a = baseline, b = metode yang diuji."""
    a = table_a.set_index("query_id"); b = table_b.set_index("query_id").loc[a.index]
    rows = []
    for m in metrics:
        d = b[m] - a[m]
        if np.allclose(d, 0):
            rows.append({"metrik": m, "n_query": len(d), "rata_selisih": 0.0, "uji_terpilih": "-",
                         "p_terpilih": np.nan, "kesimpulan": "Tidak ada perbedaan (semua selisih = 0)"})
            continue
        t_stat, p_t = stats.ttest_rel(b[m], a[m])
        try:
            w_stat, p_w = stats.wilcoxon(b[m], a[m])
        except ValueError:
            w_stat, p_w = np.nan, np.nan
        p_sh = stats.shapiro(d).pvalue if len(d) >= 3 else np.nan
        use_t = (not np.isnan(p_sh)) and p_sh > alpha
        name, p = ("Paired t-test", p_t) if use_t else ("Wilcoxon", p_w)
        if np.isnan(p): verdict = "Uji tidak dapat dihitung"
        elif p < alpha: verdict = "Signifikan (" + ("lebih tinggi" if d.mean() > 0 else "lebih rendah") + ")"
        else: verdict = "Tidak signifikan"
        rows.append({"metrik": m, "n_query": len(d), "rata_selisih": d.mean(), "p_shapiro": p_sh,
                     "p_ttest": p_t, "p_wilcoxon": p_w, "uji_terpilih": name, "p_terpilih": p, "kesimpulan": verdict})
    return pd.DataFrame(rows)
