from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.embedding import get_embedding_model

class VectorMemory:
    """
    벡터 기반 메모리 - 단순 벡터 임베딩을 사용한 메모리 시스템
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", max_history_size: int = 10):
        self.conversation_history = []
        self.max_history_size = max_history_size
        self.memories = []  # 기억 저장소
        
        # 임베딩 모델 초기화
        self.embedding_model = get_embedding_model(model_name)
    
    def add_interaction(self, user_message: str, npc_response: str, 
                        context: Dict[str, Any] = None) -> None:
        """대화 이력에 새 상호작용 추가 및 기억 생성"""
        # 대화 이력 업데이트
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": npc_response
        })
        
        # 대화 이력 제한
        if len(self.conversation_history) > self.max_history_size * 2:
            self.conversation_history = self.conversation_history[-self.max_history_size * 2:]
        
        # 기억 생성 및 저장
        memory_content = f"User: {user_message}\nAssistant: {npc_response}"
        memory_embedding = self.embedding_model.encode(memory_content)
        
        memory = {
            "content": memory_content,
            "embedding": memory_embedding,
            "importance": 5,  # 기본 중요도
            "created_at": len(self.memories)  # 간단한 타임스탬프
        }
        
        self.memories.append(memory)
    
    def get_context_for_prompt(self, query: str) -> str:
        """프롬프트 생성을 위한 컨텍스트 검색"""
        # 최근 대화 이력
        history_text = ""
        for entry in self.conversation_history:
            history_text += f"{entry['role'].capitalize()}: {entry['content']}\n"
        
        # 관련 기억
        relevant_memories = self.get_relevant_memories(query)
        memories_text = ""
        
        if relevant_memories:
            memories_text = "Relevant memories:\n"
            for i, memory in enumerate(relevant_memories):
                memories_text += f"{i+1}. {memory['content']}\n"
        
        return f"Recent conversation:\n{history_text}\n{memories_text}"
    
    def get_relevant_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """관련 기억 검색"""
        if not self.memories:
            return []
        
        # 쿼리 임베딩
        query_embedding = self.embedding_model.encode(query)
        
        # 코사인 유사도 계산
        similarities = []
        for memory in self.memories:
            similarity = cosine_similarity(
                [query_embedding], 
                [memory["embedding"]]
            )[0][0]
            similarities.append((memory, similarity))
        
        # 유사도 기준 정렬
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 상위 결과 반환
        return [item[0] for item in similarities[:limit]] 
