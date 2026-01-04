import os
import json
import numpy as np
from typing import Dict, List, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity
from utils.embedding import get_embedding_model

class VectorDB:
    """
    간단한 벡터 데이터베이스 - 텍스트 임베딩 저장 및 검색
    파일 기반 스토리지 사용
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 data_dir: str = "data/vector_db"):
        self.model_name = model_name
        self.data_dir = data_dir
        self.vectors = {}  # 인메모리 벡터 캐시
        self.metadata = {}  # 메타데이터 캐시
        
        # 데이터 디렉토리 생성
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 임베딩 모델 초기화
        self.embedding_model = get_embedding_model(model_name)
        
        # 기존 데이터 로드
        self._load_db()
    
    def add_item(self, item_id: str, text: str, metadata: Dict[str, Any] = None) -> str:
        """새 항목 추가"""
        # 텍스트 임베딩 생성
        embedding = self.embedding_model.encode(text)
        
        # 데이터 저장
        self.vectors[item_id] = embedding
        self.metadata[item_id] = {
            "text": text,
            "metadata": metadata or {}
        }
        
        # 디스크에 저장
        self._save_item(item_id, embedding, text, metadata)
        
        return item_id
    
    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """쿼리와 유사한 항목 검색"""
        if not self.vectors:
            return []
            
        # 쿼리 임베딩
        query_embedding = self.embedding_model.encode(query)
        
        # 유사도 계산
        results = []
        for item_id, embedding in self.vectors.items():
            similarity = cosine_similarity([query_embedding], [embedding])[0][0]
            results.append({
                "id": item_id,
                "similarity": similarity,
                "text": self.metadata[item_id]["text"],
                "metadata": self.metadata[item_id]["metadata"]
            })
        
        # 유사도 기준 정렬 및 상위 결과 반환
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:limit]
    
    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        """특정 ID의 항목 조회"""
        if item_id not in self.metadata:
            return None
            
        return {
            "id": item_id,
            "text": self.metadata[item_id]["text"],
            "metadata": self.metadata[item_id]["metadata"],
            "embedding": self.vectors[item_id].tolist()
        }
    
    def delete_item(self, item_id: str) -> bool:
        """항목 삭제"""
        if item_id not in self.metadata:
            return False
            
        # 메모리에서 삭제
        del self.vectors[item_id]
        del self.metadata[item_id]
        
        # 파일 삭제
        item_path = os.path.join(self.data_dir, f"{item_id}.json")
        if os.path.exists(item_path):
            os.remove(item_path)
            
        return True
    
    def _save_item(self, item_id: str, embedding: np.ndarray, 
                 text: str, metadata: Dict[str, Any]) -> None:
        """항목을 디스크에 저장"""
        item_data = {
            "id": item_id,
            "text": text,
            "metadata": metadata or {},
            "embedding": embedding.tolist()
        }
        
        item_path = os.path.join(self.data_dir, f"{item_id}.json")
        with open(item_path, 'w', encoding='utf-8') as f:
            json.dump(item_data, f, ensure_ascii=False, indent=2)
    
    def _load_db(self) -> None:
        """기존 데이터베이스 로드"""
        if not os.path.exists(self.data_dir):
            return
            
        for filename in os.listdir(self.data_dir):
            if not filename.endswith(".json"):
                continue
                
            item_path = os.path.join(self.data_dir, filename)
            with open(item_path, 'r', encoding='utf-8') as f:
                try:
                    item_data = json.load(f)
                    item_id = item_data["id"]
                    
                    # 메모리에 로드
                    self.vectors[item_id] = np.array(item_data["embedding"])
                    self.metadata[item_id] = {
                        "text": item_data["text"],
                        "metadata": item_data["metadata"]
                    }
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
    
    def clear_db(self) -> None:
        """데이터베이스 초기화"""
        self.vectors = {}
        self.metadata = {}
        
        if os.path.exists(self.data_dir):
            for filename in os.listdir(self.data_dir):
                if filename.endswith(".json"):
                    os.remove(os.path.join(self.data_dir, filename))


def reset_vector_database(data_dir: str = "data/vector_db", model_name: str = "all-MiniLM-L6-v2") -> None:
    """벡터 데이터베이스 초기화 (외부 호출용)"""
    db = VectorDB(model_name=model_name, data_dir=data_dir)
    db.clear_db()
