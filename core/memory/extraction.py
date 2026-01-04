from typing import Dict, List, Any, Optional
from ..llm.llm_interface import LLMInterface
from ..llm.prompt_templates import PromptTemplates
from utils.json_utils import parse_json_safely

class MemoryExtractor:
    def __init__(self, llm: LLMInterface):
        self.llm = llm
    
    def extract_memories(self, user_message: str, npc_response: str, 
                        context: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """대화에서 중요 기억 추출"""
        prompt = PromptTemplates.memory_extraction_template(user_message, npc_response)
        
        response = self.llm.generate_response(
            prompt,
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        memories = parse_json_safely(response, default=[])
        if isinstance(memories, list) and memories:
            return memories
        if isinstance(memories, dict) and memories:
            return [memories]
        return [{
            "content": response.strip(),
            "entities": ["unknown"],
            "importance": 5
        }]

    def extract_memories_from_context(self, conversation_history: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """최근 대화 맥락에서 중요 기억 추출 (사후 사고용)"""
        context_text = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in conversation_history])
        prompt = f"""
        Analyze the following recent conversation and extract 1-3 important memories.
        Each memory should include:
        - content (concise statement)
        - entities (list)
        - importance (1-10)

        Conversation:
        {context_text}

        Return a JSON list:
        [
          {{"content": "...", "entities": ["..."], "importance": 5}}
        ]
        """
        response = self.llm.generate_response(
            prompt,
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        memories = parse_json_safely(response, default=[])
        if isinstance(memories, list) and memories:
            return memories
        if isinstance(memories, dict) and memories:
            return [memories]
        return [{
            "content": "Summary of recent conversation.",
            "entities": ["unknown"],
            "importance": 5
        }]
