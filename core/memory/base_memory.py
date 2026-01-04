from typing import Dict, List, Any, Optional

class BaseMemory:
    """
    기본 메모리 클래스 - 메모리 기능이 없는 모델용
    대화 이력만 유지하고 장기 기억은 없음
    """
    
    def __init__(self, max_history_size: int = 10):
        self.conversation_history = []
        self.max_history_size = max_history_size
    
    def add_interaction(self, user_message: str, npc_response: str, 
                        context: Dict[str, Any] = None) -> None:
        """대화 이력에 새 상호작용 추가"""
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": npc_response
        })
        
        # 대화 이력 개수 제한
        if len(self.conversation_history) > self.max_history_size * 2:
            self.conversation_history = self.conversation_history[-self.max_history_size * 2:]
    
    def get_context_for_prompt(self, query: str) -> str:
        """프롬프트 생성을 위한 컨텍스트 검색"""
        # 단순히 최근 대화 이력만 반환
        history_text = ""
        for entry in self.conversation_history:
            history_text += f"{entry['role'].capitalize()}: {entry['content']}\n"
            
        return f"Recent conversation:\n{history_text}"
        
    def get_relevant_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """관련 기억 검색 - 기본 메모리에는 없음"""
        return []  # 기억이 없으므로 빈 리스트 반환 