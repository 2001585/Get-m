from functools import lru_cache
from typing import List, Optional
import os

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = "all-MiniLM-L6-v2",
                        cache_dir: Optional[str] = None) -> SentenceTransformer:
    """임베딩 모델 캐시 반환 (반복 로딩 방지)"""
    cache_dir = cache_dir or os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE")
    if not cache_dir:
        cache_dir = os.path.join(os.getcwd(), "data", "hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return SentenceTransformer(model_name, cache_folder=cache_dir)


def embed_texts(texts: List[str], model_name: str = "all-MiniLM-L6-v2"):
    """텍스트 리스트 임베딩"""
    model = get_embedding_model(model_name)
    return model.encode(texts)
