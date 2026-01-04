from typing import Dict, List, Any, Optional
from ..llm.llm_interface import LLMInterface
from ..memory.memory_manager import MemoryManager
from ..memory.base_memory import BaseMemory
from ..memory.vector_memory import VectorMemory
from ..memory.tim_memory import TiMMemory
from ..memory.getm_memory import GETMMemory
from .persona import Persona

class NPCAgent:
    def __init__(self, 
                npc_id: str,
                llm: LLMInterface, 
                memory=None,
                memory_manager=None,
                persona: Persona=None,
                max_response_tokens: Optional[int] = None):
        self.npc_id = npc_id
        self.llm = llm
        
        # memory_manager와 memory 중 하나만 제공되어야 함
        if memory_manager and memory:
            raise ValueError("memory_manager와 memory 중 하나만 제공해야 합니다")
        
        # memory가 제공된 경우 (새 구현)
        if memory:
            self.memory = memory
            self.memory_manager = None
        # memory_manager가 제공된 경우 (기존 구현 호환)
        elif memory_manager:
            self.memory_manager = memory_manager
            # NPC ID 설정하여 memory_manager가 올바른 NPC 컨텍스트에서 작동하도록 함
            self.memory_manager.set_npc_id(npc_id)
            self.memory = None
        # 둘 다 제공되지 않은 경우 기본 메모리 생성
        else:
            self.memory = BaseMemory()
            self.memory_manager = None
            
        self.persona = persona
        self.conversation_history = []
        self.max_response_tokens = max_response_tokens
    
    def respond(self, user_message: str, context: Dict[str, Any] = None) -> str:
        """사용자 메시지에 응답"""
        # 대화 이력 업데이트
        self.conversation_history.append({"role": "user", "content": user_message})

        # 그래프 기반 관계 질문은 메모리에서 직접 응답 시도
        response = None
        if self.memory and hasattr(self.memory, "answer_query"):
            try:
                direct_answer = self.memory.answer_query(user_message)
            except Exception:
                direct_answer = None
            if direct_answer:
                response = f"{direct_answer}"

        if response is None:
            # 프롬프트 구성
            prompt = self._construct_prompt(user_message, context)

            # 응답 생성
            if self.max_response_tokens:
                response = self.llm.generate_response(prompt, max_tokens=self.max_response_tokens)
            else:
                response = self.llm.generate_response(prompt)
        
        # 대화 이력 업데이트
        self.conversation_history.append({"role": "assistant", "content": response})
        
        # 메모리 시스템에 대화 저장
        if self.memory:
            self.memory.add_interaction(user_message, response, context)
        elif self.memory_manager:
            self.memory_manager.add_interaction(user_message, response, context)
        
        return response
    
    def _construct_prompt(self, user_message: str, context: Dict[str, Any] = None) -> str:
        """LLM 요청을 위한 프롬프트 구성"""
        # 페르소나 정보
        persona_info = ""
        if self.persona:
            persona_info = f"""Character Information:
Name: {self.persona.name}
Traits: {', '.join([f'{trait}: {score}' for trait, score in self.persona.traits.items()])}
Background: {self.persona.background}"""
        
        # 메모리 또는 메모리 매니저에서 컨텍스트 검색
        if self.memory:
            memory_context = self.memory.get_context_for_prompt(user_message)
        elif self.memory_manager:
            memory_context = self.memory_manager.get_context_for_prompt(user_message)
        else:
            memory_context = ""
        
        # 맥락 정보 포맷팅
        context_text = ""
        if context:
            context_text = "Current context:\n"
            for key, value in context.items():
                context_text += f"- {key}: {value}\n"
        
        # 최근 대화 이력 (최대 5턴) - 이미 메모리 시스템의 컨텍스트에 포함되어 있을 수 있음
        history_text = ""
        # 메모리 시스템이 없는 경우에만 최근 대화 이력 포함
        if not self.memory and not self.memory_manager:
            recent_history = self.conversation_history[-5:] if len(self.conversation_history) > 0 else []
            history_text = "Recent conversation:\n" if recent_history else ""
            for item in recent_history:
                history_text += f"{item['role']}: {item['content']}\n"
        
        # 직접적인 응답을 유도하기 위한 명확한 지시사항
        character_name = self.persona.name if self.persona else "NPC"
        
        # 최종 프롬프트 구성
        prompt = f"""You are roleplaying as {character_name}. You must directly respond to the user as {character_name} without any meta-commentary or notes.

{persona_info}

{context_text}

{memory_context}

{history_text}

User: {user_message}

{character_name}:"""
        
        return prompt
