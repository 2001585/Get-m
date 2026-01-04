import os
import json
import networkx as nx
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import numpy as np

class GraphDB:
    """
    간단한 그래프 데이터베이스 - NetworkX 기반
    파일 기반 스토리지 사용
    """
    
    def __init__(self, data_dir: str = "data/graph_db"):
        self.data_dir = data_dir
        self.graph = nx.DiGraph()
        
        # 데이터 디렉토리 생성
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 기존 데이터 로드
        self._load_db()
    
    def add_node(self, node_id: str, node_type: str, 
                properties: Dict[str, Any] = None) -> str:
        """새 노드 추가"""
        if node_id not in self.graph:
            node_data = self._serialize_properties(properties or {})
            node_data["type"] = node_type
            node_data["created_at"] = datetime.now().isoformat()
            node_data["updated_at"] = datetime.now().isoformat()
            
            self.graph.add_node(node_id, **node_data)
            self._save_db()
            
        return node_id
    
    def add_edge(self, source_id: str, target_id: str, edge_type: str,
               properties: Dict[str, Any] = None) -> Tuple[str, str]:
        """새 엣지 추가"""
        # 노드가 존재하는지 확인
        if source_id not in self.graph:
            raise ValueError(f"Source node {source_id} not found")
        if target_id not in self.graph:
            raise ValueError(f"Target node {target_id} not found")
        
        edge_data = self._serialize_properties(properties or {})
        edge_data["type"] = edge_type
        edge_data["created_at"] = datetime.now().isoformat()
        
        self.graph.add_edge(source_id, target_id, **edge_data)
        self._save_db()
        
        return (source_id, target_id)
    
    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """노드 조회"""
        if node_id not in self.graph:
            return None
            
        node_data = dict(self.graph.nodes[node_id])
        node_data["id"] = node_id
        
        return node_data
    
    def get_connected_nodes(self, node_id: str, edge_type: Optional[str] = None,
                          direction: str = "outgoing", max_depth: int = 1) -> List[Dict[str, Any]]:
        """연결된 노드 조회"""
        if node_id not in self.graph:
            return []
            
        connected_nodes = []
        
        if direction == "outgoing" or direction == "both":
            # 나가는 엣지
            for _, target in self.graph.out_edges(node_id):
                edge_data = self.graph.edges[node_id, target]
                if edge_type is None or edge_data.get("type") == edge_type:
                    node_data = dict(self.graph.nodes[target])
                    node_data["id"] = target
                    node_data["edge"] = edge_data
                    connected_nodes.append(node_data)
        
        if direction == "incoming" or direction == "both":
            # 들어오는 엣지
            for source, _ in self.graph.in_edges(node_id):
                edge_data = self.graph.edges[source, node_id]
                if edge_type is None or edge_data.get("type") == edge_type:
                    node_data = dict(self.graph.nodes[source])
                    node_data["id"] = source
                    node_data["edge"] = edge_data
                    connected_nodes.append(node_data)
        
        return connected_nodes
    
    def search_nodes(self, node_type: Optional[str] = None, 
                   properties: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """노드 검색"""
        results = []
        properties = properties or {}
        
        for node_id, node_data in self.graph.nodes(data=True):
            # 타입 필터링
            if node_type is not None and node_data.get("type") != node_type:
                continue
                
            # 속성 필터링
            match = True
            for key, value in properties.items():
                if key not in node_data or node_data[key] != value:
                    match = False
                    break
                    
            if match:
                result = dict(node_data)
                result["id"] = node_id
                results.append(result)
                
        return results
    
    def update_node(self, node_id: str, properties: Dict[str, Any]) -> bool:
        """노드 속성 업데이트"""
        if node_id not in self.graph:
            return False
            
        # 기존 데이터 가져오기
        node_data = dict(self.graph.nodes[node_id])
        
        # 업데이트
        node_data.update(self._serialize_properties(properties))
        node_data["updated_at"] = datetime.now().isoformat()
        
        # 그래프에 적용
        nx.set_node_attributes(self.graph, {node_id: node_data})
        self._save_db()
        
        return True
    
    def delete_node(self, node_id: str) -> bool:
        """노드 삭제"""
        if node_id not in self.graph:
            return False
            
        self.graph.remove_node(node_id)
        self._save_db()
        
        return True
    
    def get_shortest_path(self, source_id: str, target_id: str) -> List[str]:
        """두 노드 간 최단 경로 탐색"""
        if source_id not in self.graph or target_id not in self.graph:
            return []
            
        try:
            path = nx.shortest_path(self.graph, source=source_id, target=target_id)
            return path
        except nx.NetworkXNoPath:
            return []
    
    def _save_db(self) -> None:
        """그래프 저장"""
        # 노드 저장
        nodes_data = {}
        for node_id, node_data in self.graph.nodes(data=True):
            nodes_data[node_id] = dict(node_data)
        
        # 엣지 저장
        edges_data = []
        for source, target, edge_data in self.graph.edges(data=True):
            edges_data.append({
                "source": source,
                "target": target,
                "data": dict(edge_data)
            })
        
        # 데이터 구성
        db_data = {
            "nodes": nodes_data,
            "edges": edges_data,
            "updated_at": datetime.now().isoformat()
        }
        
        # 파일에 저장
        db_path = os.path.join(self.data_dir, "graph.json")
        with open(db_path, 'w', encoding='utf-8') as f:
            json.dump(db_data, f, ensure_ascii=False, indent=2)
    
    def _load_db(self) -> None:
        """그래프 로드"""
        db_path = os.path.join(self.data_dir, "graph.json")
        if not os.path.exists(db_path):
            return
            
        with open(db_path, 'r', encoding='utf-8') as f:
            try:
                db_data = json.load(f)
                
                # 그래프 초기화
                self.graph = nx.DiGraph()
                
                # 노드 로드
                for node_id, node_data in db_data.get("nodes", {}).items():
                    self.graph.add_node(node_id, **node_data)
                
                # 엣지 로드
                for edge in db_data.get("edges", []):
                    source = edge["source"]
                    target = edge["target"]
                    edge_data = edge["data"]
                    self.graph.add_edge(source, target, **edge_data)
            except Exception as e:
                print(f"Error loading graph database: {e}")
    
    def clear_db(self) -> None:
        """데이터베이스 초기화"""
        self.graph = nx.DiGraph()
        
        db_path = os.path.join(self.data_dir, "graph.json")
        if os.path.exists(db_path):
            os.remove(db_path)

    @staticmethod
    def _serialize_properties(props: Dict[str, Any]) -> Dict[str, Any]:
        """JSON 직렬화를 위한 속성 변환"""
        serialized = {}
        for key, value in props.items():
            if isinstance(value, np.ndarray):
                serialized[key] = value.tolist()
            else:
                serialized[key] = value
        return serialized


def reset_graph_database(data_dir: str = "data/graph_db") -> None:
    """그래프 데이터베이스 초기화 (외부 호출용)"""
    db = GraphDB(data_dir=data_dir)
    db.clear_db()
