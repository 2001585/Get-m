import networkx as nx
from typing import Dict, List, Any, Optional
from datetime import datetime
from database.graph_db import GraphDB

class GraphMemoryStore:
    def __init__(self, data_dir: Optional[str] = None, graph_db: Optional[GraphDB] = None):
        # 그래프 초기화 (NetworkX 사용)
        self.graph_db = graph_db or (GraphDB(data_dir=data_dir) if data_dir else None)
        self.memory_graph = self.graph_db.graph if self.graph_db else nx.DiGraph()
        
    def add_entity(self, entity_id: str, entity_type: str, properties: Dict[str, Any]) -> str:
        """메모리 그래프에 새로운 엔티티 추가"""
        if entity_id not in self.memory_graph:
            properties = properties.copy()
            properties["type"] = entity_type
            properties["created_at"] = datetime.now().isoformat()
            properties["updated_at"] = datetime.now().isoformat()
            if self.graph_db:
                self.graph_db.add_node(entity_id, entity_type, properties)
            else:
                self.memory_graph.add_node(entity_id, **properties)
        else:
            self.update_entity(entity_id, properties)
        return entity_id
    
    def add_relation(self, source_id: str, target_id: str, relation_type: str, 
                    properties: Dict[str, Any] = None) -> None:
        """두 엔티티 간 관계 추가"""
        if properties is None:
            properties = {}
        
        properties["type"] = relation_type
        properties["created_at"] = datetime.now().isoformat()

        # 노드가 없으면 기본 엔티티로 생성
        if source_id not in self.memory_graph:
            self.add_entity(source_id, "entity", {"name": source_id})
        if target_id not in self.memory_graph:
            self.add_entity(target_id, "entity", {"name": target_id})
        
        if self.graph_db:
            self.graph_db.add_edge(source_id, target_id, relation_type, properties)
        else:
            self.memory_graph.add_edge(source_id, target_id, **properties)
    
    def get_related_entities(self, entity_id: str, relation_type: Optional[str] = None,
                           max_depth: int = 2) -> List[Dict[str, Any]]:
        """특정 엔티티와 관련된 엔티티들 검색"""
        related = []
        
        # BFS로 연결된 노드 찾기
        for depth in range(1, max_depth + 1):
            paths = nx.single_source_shortest_path_length(self.memory_graph, entity_id, cutoff=depth)
            for node, path_length in paths.items():
                if node == entity_id:
                    continue
                    
                if path_length == depth:
                    node_data = self.memory_graph.nodes[node].copy()
                    node_data["id"] = node
                    related.append(node_data)
        
        return related

    def update_entity(self, entity_id: str, properties: Dict[str, Any]) -> bool:
        """엔티티 업데이트"""
        if entity_id not in self.memory_graph:
            return False
        properties = properties.copy()
        properties["updated_at"] = datetime.now().isoformat()
        if self.graph_db:
            return self.graph_db.update_node(entity_id, properties)
        self.memory_graph.nodes[entity_id].update(properties)
        return True

    def find_memories_by_entity(self, entity_id: str) -> List[Dict[str, Any]]:
        """특정 엔티티와 연결된 기억 노드 조회"""
        memories = []
        if entity_id not in self.memory_graph:
            return memories
        for src, target, edge_data in self.memory_graph.in_edges(entity_id, data=True):
            if edge_data.get("type") == "involves":
                node_data = self.memory_graph.nodes[src].copy()
                node_data["id"] = src
                memories.append(node_data)
        return memories

    def find_similar_memories(self, content: str, limit: int = 5) -> List[Dict[str, Any]]:
        """간단한 토큰 겹침 기반 유사 기억 검색"""
        tokens = set(content.lower().split())
        results = []
        for node_id, data in self.memory_graph.nodes(data=True):
            if data.get("type") != "memory":
                continue
            memory_tokens = set(str(data.get("content", "")).lower().split())
            overlap = len(tokens.intersection(memory_tokens))
            if overlap == 0:
                continue
            score = overlap / max(len(tokens), 1)
            item = data.copy()
            item["id"] = node_id
            item["score"] = score
            results.append(item)
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results[:limit]
