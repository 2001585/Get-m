from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.embedding import get_embedding_model
from ..llm.llm_interface import LLMInterface
from utils.json_utils import parse_json_safely

class TiMMemory:
    """
    Think-in-Memory (TiM) 메모리 - 사후 사고 메커니즘 구현
    대화 후 추가적인 사고 과정을 통해 기억을 정제하고 일반화
    """
    
    def __init__(self, llm: LLMInterface, model_name: str = "all-MiniLM-L6-v2",
                 max_history_size: int = 10, post_think_window: int = 5):
        self.llm = llm  # LLM 인터페이스
        self.conversation_history = []
        self.max_history_size = max_history_size
        self.memories = []  # 기억 저장소
        self.post_think_window = post_think_window
        
        # 임베딩 모델 초기화
        self.embedding_model = get_embedding_model(model_name)
    
    def add_interaction(self, user_message: str, npc_response: str, 
                        context: Dict[str, Any] = None) -> None:
        """대화 이력에 새 상호작용 추가 및 사후 사고로 기억 생성"""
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
        
        # 사후 사고를 통한 기억 생성 (최근 대화 컨텍스트 사용)
        insights = self._post_think()
        
        # 통찰력을 기억으로 저장
        for insight in insights:
            memory_embedding = self.embedding_model.encode(insight["content"])
            
            memory = {
                "content": insight["content"],
                "embedding": memory_embedding,
                "importance": insight.get("importance", 5),
                "created_at": len(self.memories)  # 간단한 타임스탬프
            }
            
            self.memories.append(memory)
    
    def _post_think(self) -> List[Dict[str, Any]]:
        """사후 사고를 통한 통찰력 생성 (최근 N턴 기반)"""
        context_turns = self.conversation_history[-self.post_think_window * 2:]
        context_text = "\n".join(
            [f"{m['role'].capitalize()}: {m['content']}" for m in context_turns]
        )
        prompt = (
            "Analyze the following recent conversation and extract 1-3 important insights or memories.\n"
            "Each memory should be concise and focus on facts, preferences, or key information.\n\n"
            f"Conversation:\n{context_text}\n\n"
            "For each memory, provide:\n"
            "1. Memory content (a concise statement of the important information)\n"
            "2. Importance score (1-10, where 10 is extremely important)\n\n"
            "Format each memory as a JSON object:\n"
            "{\n"
            "  \"content\": \"memory statement\",\n"
            "  \"importance\": importance_score\n"
            "}\n\n"
            "Return a list of these objects in valid JSON format only. No explanations, no markdown.\n"
            "If nothing is extractable, return []."
        )
        
        response = self.llm.generate_response(
            prompt,
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        insights = parse_json_safely(response, default=[])
        if isinstance(insights, list) and insights:
            return insights
        if isinstance(insights, dict) and insights:
            return [insights]
        return [{
            "content": "User and assistant exchanged information in the recent conversation.",
            "importance": 5
        }]
    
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
                memories_text += f"{i+1}. {memory['content']} (Importance: {memory.get('importance', 5)})\n"
        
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
            # 중요도와 유사도를 함께 고려 (가중치 부여)
            adjusted_score = similarity * (memory.get("importance", 5) / 5)
            similarities.append((memory, adjusted_score))
        
        # 조정된 점수 기준 정렬
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 상위 결과 반환
        return [item[0] for item in similarities[:limit]] 
