import re
from typing import List


def normalize_text(text: str) -> str:
    """간단한 텍스트 정규화"""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def simple_tokenize(text: str) -> List[str]:
    """공백 기반 토큰화"""
    return normalize_text(text).split()
