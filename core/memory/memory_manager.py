from typing import Dict, List, Any, Optional
from datetime import datetime
from .graph_store import GraphMemoryStore
from .extraction import MemoryExtractor
from .update import MemoryUpdater
from ..llm.llm_interface import LLMInterface

class MemoryManager:
    def __init__(self, llm: LLMInterface, graph_store: GraphMemoryStore,
                 vector_db=None, post_think_window: int = 5):
        self.llm = llm
        self.graph_store = graph_store
        self.extractor = MemoryExtractor(llm)
        self.updater = MemoryUpdater(llm, graph_store)
        self.npc_id = None  # 현재 NPC ID 저장
        self.vector_db = vector_db
        self.post_think_window = post_think_window
        self.conversation_history: List[Dict[str, str]] = []
        
    def set_npc_id(self, npc_id: str):
        """현재 NPC ID 설정"""
        self.npc_id = npc_id
        # NPC 노드가 없으면 생성
        if npc_id not in self.graph_store.memory_graph:
            self.graph_store.add_entity(npc_id, "npc", {"name": npc_id})
        
    def add_interaction(self, user_message: str, npc_response: str, 
                     context: Dict[str, Any] = None) -> None:
        """상호작용 추가 (BaseMemory와 호환)"""
        if self.npc_id is None:
            raise ValueError("상호작용을 처리하기 전에 set_npc_id()를 호출해야 합니다")

        # 대화 이력 업데이트
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": npc_response})
        if len(self.conversation_history) > self.post_think_window * 2:
            self.conversation_history = self.conversation_history[-self.post_think_window * 2:]
            
        self.process_new_interaction(self.npc_id, user_message, npc_response, context)
    
    def get_context_for_prompt(self, query: str, limit: int = 5) -> str:
        """프롬프트에 포함될 컨텍스트 생성 (BaseMemory와 호환)"""
        if self.npc_id is None:
            raise ValueError("컨텍스트를 가져오기 전에 set_npc_id()를 호출해야 합니다")
            
        memories = self.retrieve_relevant_memories(self.npc_id, query, limit)
        
        # 메모리 포맷팅
        context = ""
        if memories:
            context = "Relevant memories:\n"
            for i, memory in enumerate(memories):
                context += f"{i+1}. {memory.get('content', 'Unknown memory')} (Importance: {memory.get('importance', 5)})\n"
        
        return context
        
    def process_new_interaction(self, npc_id: str, user_message: str, npc_response: str, 
                              context: Dict[str, Any] = None) -> None:
        """새로운 상호작용 처리 및 기억 업데이트"""
        # 메모리 추출
        extracted_memories = self.extractor.extract_memories(user_message, npc_response, context)
        
        for memory in extracted_memories:
            self._integrate_memory(npc_id, memory)

        # 사후 사고: 최근 대화 맥락에서 추가 기억 추출
        if self.conversation_history:
            post_memories = self.extractor.extract_memories_from_context(
                self.conversation_history[-self.post_think_window * 2:]
            )
            for memory in post_memories:
                self._integrate_memory(npc_id, memory, is_post_think=True)
    
    def retrieve_relevant_memories(self, npc_id: str, query: str, 
                                 limit: int = 5) -> List[Dict[str, Any]]:
        """현재 대화 맥락에 관련된 기억 검색"""
        # 간소화된 구현: NPC가 기억한 모든 메모리 반환
        memories = []
        for node in self.graph_store.memory_graph.neighbors(npc_id):
            if self.graph_store.memory_graph.edges[npc_id, node]["type"] == "remembered":
                memory = self.graph_store.memory_graph.nodes[node].copy()
                memory["id"] = node
                memories.append(memory)
        
        # 중요도 기준 정렬 및 상위 반환
        memories.sort(key=lambda x: x.get("importance", 0), reverse=True)
        return memories[:limit]
        
    def get_relevant_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """관련 기억 검색 (BaseMemory와 호환)"""
        if self.npc_id is None:
            raise ValueError("기억을 검색하기 전에 set_npc_id()를 호출해야 합니다")
            
        return self.retrieve_relevant_memories(self.npc_id, query, limit)

    def _integrate_memory(self, npc_id: str, memory: Dict[str, Any], is_post_think: bool = False) -> None:
        """기억 통합 + 충돌 해결"""
        # 유사 기억 검색
        similar_memories = self._find_similar_memories(memory)

        # 충돌 해결
        result = self.updater.resolve_conflict(memory, similar_memories)
        action = result.get("action", "add")
        merged_content = result.get("merged_content")

        if action == "skip":
            return

        if action == "invalidate":
            for mem in similar_memories:
                mem_id = mem.get("id")
                if mem_id:
                    self.graph_store.update_entity(mem_id, {
                        "valid": False,
                        "invalidated_at": mem.get("invalidated_at") or datetime.now().isoformat()
                    })
            # 새 기억도 추가
            action = "add"

        if action == "merge" and merged_content:
            memory = memory.copy()
            memory["content"] = merged_content

        memory_id = f"memory_{len(self.graph_store.memory_graph.nodes) + 1}"
        memory_payload = memory.copy()
        if is_post_think:
            memory_payload["source"] = "post_think"

        self.graph_store.add_entity(memory_id, "memory", memory_payload)
        self.graph_store.add_relation(npc_id, memory_id, "remembered")

        # 엔티티 생성 및 연결
        for entity in memory.get("entities", []):
            entity_id = f"entity_{entity}"
            if entity_id not in self.graph_store.memory_graph:
                self.graph_store.add_entity(entity_id, "entity", {"name": entity})
            self.graph_store.add_relation(memory_id, entity_id, "involves")

        # 벡터 DB에 저장 (선택)
        if self.vector_db:
            try:
                self.vector_db.add_item(memory_id, memory.get("content", ""), {
                    "npc_id": npc_id,
                    "source": "post_think" if is_post_think else "interaction"
                })
            except Exception:
                pass

    def _find_similar_memories(self, memory: Dict[str, Any], limit: int = 5) -> List[Dict[str, Any]]:
        """유사 기억 검색 (벡터 DB 우선, 없으면 그래프 기반 간단 검색)"""
        content = memory.get("content", "")
        if self.vector_db:
            try:
                results = self.vector_db.search(content, limit=limit)
                # VectorDB 결과를 GraphMemoryStore 노드로 매핑
                mapped = []
                for r in results:
                    node_id = r.get("id")
                    if node_id in self.graph_store.memory_graph:
                        node_data = self.graph_store.memory_graph.nodes[node_id].copy()
                        node_data["id"] = node_id
                        node_data["similarity"] = r.get("similarity", 0)
                        mapped.append(node_data)
                return mapped
            except Exception:
                pass

        return self.graph_store.find_similar_memories(content, limit=limit)
