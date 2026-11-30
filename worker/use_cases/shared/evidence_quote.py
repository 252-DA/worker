"""
Kiểm câu trích nguyên văn (``evidence_quote``) có thật trong đoạn nguồn.

LLM hay viết "theo tài liệu" mà tài liệu không nói vậy; bắt model chép nguyên
văn rồi để code so chuỗi là cách kiểm rẻ và chắc nhất. Bước này chỉ chứng
minh căn cứ CÓ THẬT; căn cứ có đủ chứng minh đáp án hay không do giám khảo xét.

So trên dạng đã chuẩn hoá ở cả hai phía: Unicode NFKC, chữ thường, bỏ gạch
nối/gạch ngang và dấu nháy kiểu chữ, gộp mọi khoảng trắng — text PDF hay ngắt
dòng và ngắt từ giữa câu. Câu trích có dấu lược (…, ...) được tách thành các
mẩu, mỗi mẩu tối thiểu ``MIN_PIECE_CHARS`` ký tự và phải xuất hiện đúng thứ tự
trong CÙNG một đoạn.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

MIN_PIECE_CHARS = 20

_ELLIPSIS = re.compile(r"\s*(?:…|\.{3,}|\[\s*(?:…|\.{3})\s*\])\s*")
# Gạch nối/gạch ngang cùng khoảng trắng quanh nó: PDF hay ngắt "data-\ndriven".
_DASHES = re.compile(r"\s*[\u00ad\u2010\u2011\u2012\u2013\u2014\u2015\u2212-]\s*")
_QUOTES = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
})
_SPACE = re.compile(r"\s+")
_WRAPPING = "\"' \t\n“”‘’«»"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTES).casefold()
    # Bỏ hẳn gạch nối thay vì đổi thành khoảng trắng: "infor-\nmation" và
    # "data-driven" ở hai phía đều về cùng một dạng.
    text = _DASHES.sub("", text)
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class QuoteMatch:
    chunk_id: str


def quote_pieces(quote: str) -> list[str]:
    """Các mẩu cần tìm; rỗng nếu câu trích quá ngắn để làm căn cứ."""
    stripped = (quote or "").strip().strip(_WRAPPING)
    pieces = [normalize(p) for p in _ELLIPSIS.split(stripped)]
    pieces = [p.strip(" .,;:") for p in pieces]
    pieces = [p for p in pieces if p]
    if not pieces or any(len(p) < MIN_PIECE_CHARS for p in pieces):
        return []
    return pieces


def _contains_in_order(haystack: str, pieces: list[str]) -> bool:
    pos = 0
    for piece in pieces:
        found = haystack.find(piece, pos)
        if found < 0:
            return False
        pos = found + len(piece)
    return True


def find_quote(quote: str, chunk_texts: Mapping[str, str]) -> QuoteMatch | None:
    """Đoạn đầu tiên (theo thứ tự đã đưa vào prompt) chứa câu trích."""
    pieces = quote_pieces(quote)
    if not pieces:
        return None
    for chunk_id, text in chunk_texts.items():
        if _contains_in_order(normalize(text), pieces):
            return QuoteMatch(chunk_id=chunk_id)
    return None


__all__ = ["MIN_PIECE_CHARS", "QuoteMatch", "find_quote", "normalize", "quote_pieces"]
