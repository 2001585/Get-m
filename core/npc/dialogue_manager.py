from typing import Dict, List, Any, Optional
from ..llm.llm_interface import LLMInterface

class DialogueManager:
    """
    대화 세션 관리를 위한 클래스
    대화 이력 관리, 대화 맥락 추적 및 대화 맥락 전환 처리
    """
    
    def __init__(self, llm: LLMInterface, max_history_size: int = 10):
        self.llm = llm
        self.max_history_size = max_history_size
        self.conversation_history = []
        self.current_context = {}
    
    def add_message(self, role: str, content: str) -> None:
        """대화 이력에 새 메시지 추가"""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
        
        # 대화 이력 개수 제한
        if len(self.conversation_history) > self.max_history_size * 2:
            self.conversation_history = self.conversation_history[-self.max_history_size * 2:]
    
    def get_conversation_history(self, limit: int = None) -> List[Dict[str, str]]:
        """대화 이력 반환"""
        if limit is None:
            return self.conversation_history.copy()
        else:
            return self.conversation_history[-limit:].copy()
    
    def update_context(self, context_updates: Dict[str, Any]) -> None:
        """대화 맥락 업데이트"""
        self.current_context.update(context_updates)
    
    def detect_context_switch(self, user_message: str) -> bool:
        """대화 맥락 전환 감지"""
        if not self.conversation_history:
            return False
            
        prompt = f"""
        Analyze the following conversation and determine if the latest user message 
        represents a significant context switch or topic change.
        
        Previous conversation:
        {self._format_recent_history(3)}
        
        Latest user message: {user_message}
        
        Does this message represent a significant context switch or new topic?
        Answer with only 'yes' or 'no'.
        """
        
        response = self.llm.generate_response(prompt).strip().lower()
        return response == "yes"
    
    def summarize_current_conversation(self) -> str:
        """현재 대화 요약"""
        if len(self.conversation_history) <= 2:
            return "Conversation just started."
            
        prompt = f"""
        Summarize the following conversation in a concise paragraph:
        
        {self._format_full_history()}
        
        Summary:
        """
        
        return self.llm.generate_response(prompt).strip()
    
    def _format_recent_history(self, turns: int) -> str:
        """최근 대화 이력 포맷팅"""
        formatted = ""
        recent_history = self.conversation_history[-(turns*2):] if len(self.conversation_history) > 0 else []
        
        for entry in recent_history:
            formatted += f"{entry['role'].capitalize()}: {entry['content']}\n"
            
        return formatted
    
    def _format_full_history(self) -> str:
        """전체 대화 이력 포맷팅"""
        formatted = ""
        
        for entry in self.conversation_history:
            formatted += f"{entry['role'].capitalize()}: {entry['content']}\n"
            
        return formatted
