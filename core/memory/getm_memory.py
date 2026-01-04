from typing import Dict, List, Any, Optional
from datetime import datetime
import re
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.embedding import get_embedding_model
from database.graph_db import GraphDB
from ..llm.llm_interface import LLMInterface
from ..llm.prompt_templates import PromptTemplates
from utils.json_utils import parse_json_safely
from .extraction import MemoryExtractor

class GETMMemory:
    """
    Graph-Enhanced Think-in-Memory (GET-M) 메모리 시스템
    그래프 기반 기억 구조와 사후 사고 메커니즘을 통합
    """
    
    def __init__(self, llm: LLMInterface, model_name: str = "all-MiniLM-L6-v2",
                 max_history_size: int = 10, post_think_window: int = 5,
                 data_dir: Optional[str] = None, graph_db: Optional[GraphDB] = None,
                 similarity_threshold: float = 0.75):
        self.llm = llm  # LLM 인터페이스
        self.conversation_history = []
        self.max_history_size = max_history_size
        self.post_think_window = post_think_window
        self.similarity_threshold = similarity_threshold
        self.extractor = MemoryExtractor(llm)
        
        # 그래프 저장소 초기화
        self.graph_db = graph_db or (GraphDB(data_dir=data_dir) if data_dir else None)
        self.memory_graph = self.graph_db.graph if self.graph_db else nx.DiGraph()
        
        # 임베딩 모델 초기화
        self.embedding_model = get_embedding_model(model_name)

        # 로드된 그래프의 임베딩 타입 보정
        self._normalize_loaded_embeddings()
    
    def add_interaction(self, user_message: str, npc_response: str, 
                        context: Dict[str, Any] = None) -> None:
        """대화 이력에 새 상호작용 추가 및 그래프 기반 기억 생성"""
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
        
        # 직접 기억 추출 (명시적 기억 요청 우선)
        direct_memories = self._extract_direct_memories(user_message, npc_response)
        for memory in direct_memories:
            self._store_memory(
                content=memory.get("content", ""),
                importance=memory.get("importance", 5),
                source="interaction"
            )

        # 사후 사고를 통한 통찰력 및 관계 추출 (최근 N턴 기반)
        insights = self._post_think()
        for insight in insights:
            self._store_memory(
                content=insight.get("content", ""),
                importance=insight.get("importance", 5),
                source="post_think"
            )

    def _extract_direct_memories(self, user_message: str, npc_response: str) -> List[Dict[str, Any]]:
        """명시적 기억 요청 또는 LLM 기반 기억 추출"""
        explicit = self._extract_explicit_memory(user_message)
        if explicit:
            return [{
                "content": explicit,
                "importance": 9
            }]

        memories = self.extractor.extract_memories(user_message, npc_response)
        return self._sanitize_memories(memories)

    @staticmethod
    def _extract_explicit_memory(user_message: str) -> Optional[str]:
        """명시적 기억 요청 문구에서 사실을 추출"""
        if not user_message:
            return None
        lowered = user_message.lower().strip()
        prefixes = [
            "remember this about me:",
            "remember this:",
            "please remember this about me:",
            "please remember this:",
            "please remember:",
            "remember:"
        ]
        for prefix in prefixes:
            if lowered.startswith(prefix):
                return user_message[len(prefix):].strip()
        return None

    @staticmethod
    def _sanitize_memories(memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """LLM 출력 메모리 정제"""
        sanitized: List[Dict[str, Any]] = []
        for mem in memories or []:
            if not isinstance(mem, dict):
                continue
            content = str(mem.get("content", "")).strip()
            if not content:
                continue
            lowered = content.lower()
            if lowered.startswith("return only") or "json" in lowered:
                continue
            if "example" in lowered and "memory" in lowered:
                continue
            sanitized.append(mem)
        return sanitized

    def _store_memory(self, content: str, importance: Any = 5, source: Optional[str] = None) -> None:
        """메모리 저장 + 엔티티/관계 그래프 반영"""
        if not content or not str(content).strip():
            return

        try:
            importance_value = int(importance)
        except Exception:
            importance_value = 5

        memory_payload = {
            "content": str(content).strip(),
            "importance": importance_value
        }

        # 유사 기억 검색 및 충돌 해결
        similar_memories = self._find_similar_memories(memory_payload["content"])
        action, merged_content = self._resolve_conflict(memory_payload, similar_memories)

        if action == "skip":
            return

        if action == "merge" and merged_content:
            memory_payload["content"] = merged_content

        memory_id = f"memory_{len(self.memory_graph.nodes) + 1}"
        memory_embedding = self.embedding_model.encode(memory_payload["content"])

        memory_attrs = {
            "type": "memory",
            "content": memory_payload["content"],
            "embedding": self._to_list_if_needed(memory_embedding),
            "importance": memory_payload.get("importance", 5),
            "created_at": datetime.now().isoformat()
        }
        if source:
            memory_attrs["source"] = source

        self._add_node(memory_id, "memory", memory_attrs)

        # 엔티티 및 관계 추출 (LLM + 규칙 기반)
        entities_relations = self._extract_entities_relations(memory_attrs["content"])
        rule_entities, rule_relations = self._extract_rule_relations(memory_attrs["content"])

        # 그래프에 엔티티 및 관계 추가
        for entity, entity_type in entities_relations["entities"]:
            entity_id = f"entity_{entity.lower().replace(' ', '_')}"

            if entity_id not in self.memory_graph:
                self._add_node(entity_id, "entity", {"name": entity, "entity_type": entity_type})

            self._add_edge(memory_id, entity_id, "mentions")

        for entity, entity_type in rule_entities:
            entity_id = f"entity_{entity.lower().replace(' ', '_')}"
            if entity_id not in self.memory_graph:
                self._add_node(entity_id, "entity", {"name": entity, "entity_type": entity_type})
            self._add_edge(memory_id, entity_id, "mentions")

        # 엔티티 간 관계 추가
        for src, relation, dst in entities_relations["relations"]:
            src_id = f"entity_{src.lower().replace(' ', '_')}"
            dst_id = f"entity_{dst.lower().replace(' ', '_')}"

            if src_id not in self.memory_graph:
                self._add_node(src_id, "entity", {"name": src, "entity_type": "unknown"})
            if dst_id not in self.memory_graph:
                self._add_node(dst_id, "entity", {"name": dst, "entity_type": "unknown"})

            if not self.memory_graph.has_edge(src_id, dst_id):
                self._add_edge(src_id, dst_id, relation)

        for src, relation, dst in rule_relations:
            src_id = f"entity_{src.lower().replace(' ', '_')}"
            dst_id = f"entity_{dst.lower().replace(' ', '_')}"

            if src_id not in self.memory_graph:
                self._add_node(src_id, "entity", {"name": src, "entity_type": "unknown"})
            if dst_id not in self.memory_graph:
                self._add_node(dst_id, "entity", {"name": dst, "entity_type": "unknown"})

            existing = self.memory_graph.get_edge_data(src_id, dst_id) if self.memory_graph.has_edge(src_id, dst_id) else None
            if existing and existing.get("type") == relation:
                continue
            self._add_edge(src_id, dst_id, relation)

    @staticmethod
    def _clean_entity(text: str) -> str:
        return text.strip().strip(".,!?\"'()[]{}")

    def _extract_rule_relations(self, text: str) -> (List[List[str]], List[List[str]]):
        """간단한 규칙 기반 관계 추출"""
        if not text:
            return [], []

        name = r"[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*"
        any_word = r"[A-Za-z][a-zA-Z]*(?:\s+[A-Za-z][a-zA-Z]*)*"

        patterns = [
            (rf"(?P<subj>{name}) is friends with (?P<obj>{name})", "friends_with", True),
            (rf"(?P<subj>{name}) works at (?P<obj>{name})", "works_at", False),
            (rf"(?P<subj>{name}) is (?P<obj>{name})'s sister", "sister_of", True),
            (rf"(?P<subj>{name}) is (?P<obj>{name})'s manager", "manager_of", False),
            (rf"(?P<subj>{name}) is located in (?P<obj>{name})", "located_in", False),
            (rf"(?P<subj>{name}) is a[n]? (?P<obj>{any_word})", "profession", False),
            (rf"(?P<subj>{name}) plays tennis with (?P<obj>{name})", "plays_tennis_with", True),
        ]

        entities: List[List[str]] = []
        relations: List[List[str]] = []

        for pattern, relation, symmetric in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                subj = self._clean_entity(match.group("subj"))
                obj = self._clean_entity(match.group("obj"))
                if not subj or not obj:
                    continue
                entities.append([subj, "unknown"])
                entities.append([obj, "unknown"])
                relations.append([subj, relation, obj])
                if symmetric:
                    # symmetric relation
                    if relation == "sister_of":
                        relations.append([obj, "sibling_of", subj])
                    else:
                        relations.append([obj, relation, subj])

        # dedupe
        seen_entities = set()
        unique_entities: List[List[str]] = []
        for entity, etype in entities:
            key = entity.lower()
            if key in seen_entities:
                continue
            seen_entities.add(key)
            unique_entities.append([entity, etype])

        seen_relations = set()
        unique_relations: List[List[str]] = []
        for src, rel, dst in relations:
            key = (src.lower(), rel, dst.lower())
            if key in seen_relations:
                continue
            seen_relations.add(key)
            unique_relations.append([src, rel, dst])

        return unique_entities, unique_relations
    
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
        return []
    
    def _extract_entities_relations(self, text: str) -> Dict[str, List]:
        """텍스트에서 엔티티 및 관계 추출"""
        prompt = PromptTemplates.entity_relation_extraction_template(text)
        response = self.llm.generate_response(
            prompt,
            temperature=0.0,
            response_format={"type": "json_object"}
        )

        result = parse_json_safely(response, default=None)
        if not isinstance(result, dict):
            return {"entities": [], "relations": []}

        raw_entities = result.get("entities", [])
        raw_relations = result.get("relations", [])

        entities: List[List[str]] = []
        for item in raw_entities:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                name = str(item[0]).strip()
                etype = str(item[1]).strip() or "unknown"
                if name:
                    entities.append([name, etype])
            elif isinstance(item, str):
                name = item.strip()
                if name:
                    entities.append([name, "unknown"])

        relations: List[List[str]] = []
        for item in raw_relations:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                src = str(item[0]).strip()
                rel = str(item[1]).strip()
                dst = str(item[2]).strip()
                if src and rel and dst:
                    relations.append([src, rel, dst])

        return {"entities": entities, "relations": relations}

    def _find_similar_memories(self, content: str, limit: int = 3) -> List[Dict[str, Any]]:
        """기존 기억 중 유사한 항목 검색"""
        memory_nodes = [n for n, d in self.memory_graph.nodes(data=True) if d.get("type") == "memory"]
        if not memory_nodes:
            return []

        query_embedding = self.embedding_model.encode(content)
        similarities = []
        for node_id in memory_nodes:
            node_data = self.memory_graph.nodes[node_id]
            embedding = node_data.get("embedding")
            if embedding is None:
                continue
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            similarity = cosine_similarity([query_embedding], [embedding])[0][0]
            if similarity >= self.similarity_threshold:
                memory_copy = dict(node_data)
                memory_copy["id"] = node_id
                memory_copy["similarity"] = similarity
                similarities.append(memory_copy)

        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:limit]

    def _resolve_conflict(self, new_memory: Dict[str, Any], similar_memories: List[Dict[str, Any]]):
        """LLM 기반 충돌 해결: add/merge/invalidate/skip"""
        if not similar_memories:
            return "add", None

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
        except Exception:
            action = "add"
            merged_content = None

        if action == "invalidate":
            for mem in similar_memories:
                node_id = mem.get("id")
                if node_id:
                    self._update_node(node_id, {"valid": False, "invalidated_at": datetime.now().isoformat()})
            return "add", None

        return action, merged_content

    def _normalize_loaded_embeddings(self) -> None:
        """로드된 그래프의 임베딩 타입 보정"""
        for node_id, data in self.memory_graph.nodes(data=True):
            if data.get("type") == "memory" and isinstance(data.get("embedding"), list):
                self.memory_graph.nodes[node_id]["embedding"] = np.array(data["embedding"])

    def _to_list_if_needed(self, value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value

    def _add_node(self, node_id: str, node_type: str, properties: Dict[str, Any]):
        if self.graph_db:
            # GraphDB는 type을 별도로 저장
            self.graph_db.add_node(node_id, node_type, properties)
        else:
            properties = properties.copy()
            properties["type"] = node_type
            self.memory_graph.add_node(node_id, **properties)

    def _update_node(self, node_id: str, properties: Dict[str, Any]):
        if self.graph_db:
            self.graph_db.update_node(node_id, properties)
        elif node_id in self.memory_graph:
            self.memory_graph.nodes[node_id].update(properties)

    def _add_edge(self, source_id: str, target_id: str, relation_type: str):
        if self.graph_db:
            self.graph_db.add_edge(source_id, target_id, relation_type)
        else:
            self.memory_graph.add_edge(source_id, target_id, type=relation_type)
    
    def get_context_for_prompt(self, query: str) -> str:
        """프롬프트 생성을 위한 컨텍스트 검색"""
        # 최근 대화 이력 (너무 긴 간섭 제거를 위해 축약)
        history_text = ""
        recent_history = self.conversation_history[-4:] if self.conversation_history else []
        for entry in recent_history:
            history_text += f"{entry['role'].capitalize()}: {entry['content']}\n"
        
        # 관련 기억
        relevant_memories = self.get_relevant_memories(query)
        memories_text = ""
        
        if relevant_memories:
            memories_text = "Relevant memories:\n"
            for i, memory in enumerate(relevant_memories):
                memories_text += f"{i+1}. {memory['content']} (Importance: {memory.get('importance', 5)})\n"
        
        # 관계 정보
        relationships_text = self._get_relationship_context(query)
        
        parts = []
        if memories_text:
            parts.append(memories_text.strip())
        if relationships_text:
            parts.append(relationships_text.strip())
        if history_text:
            parts.append("Recent conversation:\n" + history_text.strip())

        return "\n\n".join([p for p in parts if p])
    
    def get_relevant_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """관련 기억 검색"""
        memory_nodes = [n for n, d in self.memory_graph.nodes(data=True) if d.get("type") == "memory"]
        
        if not memory_nodes:
            return []
        
        # 쿼리 임베딩
        query_embedding = self.embedding_model.encode(query)
        
        # 코사인 유사도 계산
        similarities = []
        for node_id in memory_nodes:
            node_data = self.memory_graph.nodes[node_id]
            if "embedding" not in node_data:
                continue

            embedding = node_data["embedding"]
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            similarity = cosine_similarity(
                [query_embedding], 
                [embedding]
            )[0][0]
            
            # 중요도와 유사도를 함께 고려 (가중치 부여)
            adjusted_score = similarity * (node_data.get("importance", 5) / 5)
            
            # 엔티티와의 연결성도 고려
            connection_bonus = self._calculate_entity_connection_score(node_id, query)
            final_score = adjusted_score + (connection_bonus * 0.5)  # 연결성에 가중치 부여
            
            similarities.append((node_data, final_score))
        
        # 최종 점수 기준 정렬
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 상위 결과 반환
        return [item[0] for item in similarities[:limit]]
    
    def _calculate_entity_connection_score(self, memory_id: str, query: str) -> float:
        """메모리 노드와 쿼리 관련 엔티티 간의 연결성 점수 계산"""
        # 쿼리에서 가능한 엔티티 추출 (간단한 구현)
        query_words = set(query.lower().split())
        
        # 메모리 노드와 연결된 엔티티 확인
        connected_entities = [n for n in self.memory_graph.successors(memory_id) 
                           if self.memory_graph.nodes[n].get("type") == "entity"]
        
        # 엔티티 이름과 쿼리 단어 간 일치 확인
        match_score = 0
        for entity_id in connected_entities:
            entity_name = self.memory_graph.nodes[entity_id].get("name", "").lower()
            entity_words = set(entity_name.split())
            
            # 단어 일치 개수
            match_count = len(query_words.intersection(entity_words))
            match_score += match_count * 0.2  # 일치당 보너스
        
        return match_score
    
    def _get_relationship_context(self, query: str) -> str:
        """쿼리 관련 관계 정보 추출"""
        # 쿼리 관련 엔티티 찾기 (간단한 구현)
        query_words = query.lower().split()
        relevant_entities = []
        
        for node, data in self.memory_graph.nodes(data=True):
            if data.get("type") != "entity":
                continue
                
            entity_name = data.get("name", "").lower()
            if any(word in entity_name for word in query_words):
                relevant_entities.append(node)
        
        if not relevant_entities:
            return ""
            
        # 관계 정보 구성
        relationships = []
        relationship_keys = set()
        chains = []
        chain_keys = set()

        def _add_relationship(source_id: str, relation_type: str, target_id: str) -> None:
            source_name = self.memory_graph.nodes[source_id].get("name")
            target_name = self.memory_graph.nodes[target_id].get("name")
            if not source_name or not target_name:
                return

            relation = (relation_type or "related_to").strip()
            key = (source_name, relation, target_name)
            if key in relationship_keys:
                return

            relationship_keys.add(key)
            relationships.append(f"{source_name} {relation} {target_name}")

        for entity_id in relevant_entities:
            # 1홉 관계 추출
            for _, mid_id, edge_data in self.memory_graph.out_edges(entity_id, data=True):
                if self.memory_graph.nodes[mid_id].get("type") != "entity":
                    continue

                rel1 = edge_data.get("type", "related_to")
                _add_relationship(entity_id, rel1, mid_id)

                # 2홉 관계 추출 (entity -> mid -> target)
                for _, target_id, edge_data2 in self.memory_graph.out_edges(mid_id, data=True):
                    if self.memory_graph.nodes[target_id].get("type") != "entity":
                        continue

                    rel2 = edge_data2.get("type", "related_to")
                    _add_relationship(mid_id, rel2, target_id)

                    source_name = self.memory_graph.nodes[entity_id].get("name")
                    mid_name = self.memory_graph.nodes[mid_id].get("name")
                    target_name = self.memory_graph.nodes[target_id].get("name")
                    if not source_name or not mid_name or not target_name:
                        continue

                    chain_key = (source_name, rel1, mid_name, rel2, target_name)
                    if chain_key in chain_keys:
                        continue

                    chain_keys.add(chain_key)
                    chains.append(
                        f"{source_name} --{rel1}--> {mid_name} --{rel2}--> {target_name}"
                    )

        if not relationships and not chains:
            return ""

        parts = []
        if relationships:
            parts.append("Known relationships:\n" + "\n".join(relationships))
        if chains:
            parts.append("Known 2-hop chains:\n" + "\n".join(chains))
        parts.append("You may combine relationships across a chain to answer indirect questions.")

        return "\n".join(parts)

    def _find_entity_id_by_name(self, name: str) -> Optional[str]:
        if not name:
            return None
        target = name.lower()
        for node_id, data in self.memory_graph.nodes(data=True):
            if data.get("type") != "entity":
                continue
            if data.get("name", "").lower() == target:
                return node_id
        return None

    def _get_related_entity_names(self, entity_name: str, relation_types: List[str], direction: str = "out") -> List[str]:
        entity_id = self._find_entity_id_by_name(entity_name)
        if not entity_id:
            return []

        names = []
        if direction in ("out", "both"):
            for _, target, edge_data in self.memory_graph.out_edges(entity_id, data=True):
                if edge_data.get("type") not in relation_types:
                    continue
                if self.memory_graph.nodes[target].get("type") != "entity":
                    continue
                target_name = self.memory_graph.nodes[target].get("name")
                if target_name:
                    names.append(target_name)

        if direction in ("in", "both"):
            for source, _ in self.memory_graph.in_edges(entity_id):
                edge_data = self.memory_graph.edges[source, entity_id]
                if edge_data.get("type") not in relation_types:
                    continue
                if self.memory_graph.nodes[source].get("type") != "entity":
                    continue
                source_name = self.memory_graph.nodes[source].get("name")
                if source_name:
                    names.append(source_name)

        # dedupe while preserving order
        seen = set()
        unique = []
        for name in names:
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(name)
        return unique

    @staticmethod
    def _select_best_name(names: List[str]) -> Optional[str]:
        if not names:
            return None
        return sorted(names, key=lambda x: len(x), reverse=True)[0]

    def answer_query(self, query: str) -> Optional[str]:
        """관계 추론 질문에 대해 그래프 기반으로 직접 답변"""
        if not query:
            return None

        q = query.strip()
        q_lower = q.lower()

        # Indirect: company location from employee
        match = re.search(r"company\s+(?P<name>[a-zA-Z]+)\s+works\s+at.*located", q_lower)
        if match:
            person = match.group("name")
            companies = self._get_related_entity_names(person, ["works_at"])
            company = self._select_best_name(companies)
            if company:
                locations = self._get_related_entity_names(company, ["located_in"])
                location = self._select_best_name(locations)
                if location:
                    return location

        # Indirect: where does X's friend work?
        match = re.search(r"where\s+does\s+(?P<name>[a-zA-Z]+)'s\s+friend\s+work", q_lower)
        if match:
            person = match.group("name")
            friends = self._get_related_entity_names(person, ["friends_with"])
            friend = self._select_best_name(friends)
            if friend:
                workplaces = self._get_related_entity_names(friend, ["works_at"])
                workplace = self._select_best_name(workplaces)
                if workplace:
                    return workplace

        # Indirect: what does X's sister do for a living?
        match = re.search(r"what\s+does\s+(?P<name>[a-zA-Z]+)'s\s+sister\s+do\s+for\s+a\s+living", q_lower)
        if match:
            person = match.group("name")
            sisters = self._get_related_entity_names(person, ["sister_of"], direction="in")
            sister = self._select_best_name(sisters)
            if sister:
                professions = self._get_related_entity_names(sister, ["profession"])
                profession = self._select_best_name(professions)
                if profession:
                    return profession

        # Direct: friends
        match = re.search(r"who\s+is\s+(?P<name>[a-zA-Z]+)\s+friends\s+with", q_lower)
        if match:
            person = match.group("name")
            friends = self._get_related_entity_names(person, ["friends_with"])
            friend = self._select_best_name(friends)
            if friend:
                return friend

        # Direct: works at
        match = re.search(r"where\s+does\s+(?P<name>[a-zA-Z]+)\s+work", q_lower)
        if match:
            person = match.group("name")
            workplaces = self._get_related_entity_names(person, ["works_at"])
            workplace = self._select_best_name(workplaces)
            if workplace:
                return workplace

        # Direct: sister
        match = re.search(r"who\s+is\s+(?P<name>[a-zA-Z]+)'s\s+sister", q_lower)
        if match:
            person = match.group("name")
            sisters = self._get_related_entity_names(person, ["sister_of"], direction="in")
            sister = self._select_best_name(sisters)
            if sister:
                return sister

        # Direct: manager
        match = re.search(r"who\s+is\s+(?P<name>[a-zA-Z]+)'s\s+manager", q_lower)
        if match:
            person = match.group("name")
            managers = self._get_related_entity_names(person, ["manager_of"], direction="in")
            manager = self._select_best_name(managers)
            if manager:
                return manager

        # Direct: location
        match = re.search(r"where\s+is\s+(?P<name>.+?)\s+located", q_lower)
        if match:
            place = match.group("name").strip()
            locations = self._get_related_entity_names(place, ["located_in"])
            location = self._select_best_name(locations)
            if location:
                return location

        # Direct: profession
        match = re.search(r"what\s+is\s+(?P<name>[a-zA-Z]+)'s\s+profession", q_lower)
        if match:
            person = match.group("name")
            professions = self._get_related_entity_names(person, ["profession"])
            profession = self._select_best_name(professions)
            if profession:
                return profession

        # Direct: tennis partner
        match = re.search(r"who\s+is\s+(?P<name>[a-zA-Z]+)'s\s+tennis\s+partner", q_lower)
        if match:
            person = match.group("name")
            partners = self._get_related_entity_names(person, ["plays_tennis_with"])
            partner = self._select_best_name(partners)
            if partner:
                return partner

        return None
