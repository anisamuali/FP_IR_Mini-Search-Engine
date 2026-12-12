"""Aturan pembersihan korpus yang dipakai scripts/prepare_corpus.py."""
import re

# Abstrak yang bukan abstrak sungguhan, melainkan pemberitahuan penarikan artikel dari arXiv
# (mis. "This paper has been withdrawn by the authors").
_WITHDRAWN = re.compile(r"\b(?:withdrawn|retracted)\b", re.IGNORECASE)
_HAS_BEEN_WITHDRAWN = re.compile(r"\bhas been (?:withdrawn|retracted)\b", re.IGNORECASE)

# Abstrak yang menyatakan tidak ada abstrak
NO_ABSTRACT = re.compile(r"\b(?:no abstract|without abstract|abstract not available|abstract unavailable)\b", re.IGNORECASE)


def is_withdrawn(abstract: str, first_words: int = 15) -> bool:
    """True jika 'withdrawn/retracted' muncul di 15 kata pertama, atau ada frasa 'has been withdrawn'.

    Batas 15 kata mencegah salah deteksi pada abstrak biasa yang memakai kata 'withdrawn'
    (mis. "... a vertical solid plate is withdrawn from a bath").
    """
    teks = str(abstract)
    return bool(_WITHDRAWN.search(" ".join(teks.split()[:first_words])) or _HAS_BEEN_WITHDRAWN.search(teks))


def is_not_abstract(abstract: str, min_words: int) -> bool:
    """True jika abstrak terlalu pendek atau menyatakan tidak ada abstrak."""
    teks = str(abstract)
    return len(teks.split()) < min_words or bool(NO_ABSTRACT.search(teks))
