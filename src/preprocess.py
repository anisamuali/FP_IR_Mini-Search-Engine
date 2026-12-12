"""Praproses teks. Konsisten untuk dokumen dan query BM25; Cross-Encoder hanya normalisasi whitespace."""
import re

STOPWORDS = set("""
a an and are as at be been being but by can could did do does for from had has have having he her his i if in into is
it its may might of on or our shall she should so such than that the their them then there these they this those to
us was we were what when where which while who whom will with would you your also both each further here how more
most other over same some very via
""".split())


def normalize_whitespace(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def tokenize_bm25(text) -> list:
    t = str(text).lower()
    t = re.sub(r"[\$\\{}]", " ", t)        # buang pembungkus LaTeX
    tokens = re.findall(r"[^\W_]+", t)     # token alfanumerik; angka tetap dipertahankan
    return [w for w in tokens if w not in STOPWORDS]
