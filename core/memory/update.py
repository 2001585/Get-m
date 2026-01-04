from typing import Dict, List, Any, Optional
from ..llm.llm_interface import LLMInterface
from ..llm.prompt_templates import PromptTemplates
from utils.json_utils import parse_json_safely
from .graph_store import GraphMemoryStore

class MemoryUpdater:
    def __init__(self, llm: LLMInterface, graph_store: GraphMemoryStore):
        self.llm = llm
        self.graph_store = graph_store
    
    def decide_update_action(self, new_memory: Dict[str, Any], 
                           similar_memories: List[Dict[str, Any]]) -> str:
        """메모리 업데이트 결정 (추가, 병합, 무효화, 건너뛰기)"""
        if not similar_memories:
            return "add"  # 유사한 기억이 없으면 추가
        
        # LLM에게 업데이트 결정 요청
        prompt = f"""
        I have a new memory and some similar existing memories. Decide what to do:
        
        New memory: {new_memory["content"]}
        
        Similar existing memories:
        {', '.join([m["content"] for m in similar_memories])}
        
        Choose one action:
        - "add": Add as a new separate memory
        - "merge": Merge with existing memories
        - "invalidate": Mark existing memories as outdated
        - "skip": Ignore the new memory
        
        Return just one word: add, merge, invalidate, or skip.
        """
        
        response = self.llm.generate_response(prompt).strip().lower()
        if response in ["add", "merge", "invalidate", "skip"]:
            return response
        return "add"  # 기본값

    def resolve_conflict(self, new_memory: Dict[str, Any],
                         similar_memories: List[Dict[str, Any]]) -> Dict[str, Any]:
        """JSON 기반 충돌 해결 (action + merged_content)"""
        if not similar_memories:
            return {"action": "add", "merged_content": None}

        prompt = PromptTemplates.memory_conflict_resolution_template(new_memory, similar_memories)
        response = self.llm.generate_response(
            prompt,
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        try:
            result = parse_json_safely(response, default={})
            action = result.get("action", "add")
            merged_content = result.get("merged_content")
            if action not in ["add", "merge", "invalidate", "skip"]:
                action = "add"
            return {"action": action, "merged_content": merged_content}
        except Exception:
            return {"action": "add", "merged_content": None}
