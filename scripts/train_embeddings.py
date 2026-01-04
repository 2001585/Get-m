import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.config import Config
from database.graph_db import GraphDB
from database.vector_db import VectorDB


def sync_graph_to_vector(graph_dir: str, vector_dir: str):
    """그래프 메모리를 벡터 DB로 동기화"""
    config = Config.load()
    graph_db = GraphDB(data_dir=graph_dir)
    vector_db = VectorDB(model_name=config.embedding["model_name"], data_dir=vector_dir)

    memory_nodes = [(n, d) for n, d in graph_db.graph.nodes(data=True) if d.get("type") == "memory"]
    if not memory_nodes:
        print("메모리 노드가 없습니다.")
        return

    for node_id, data in memory_nodes:
        content = data.get("content", "")
        if not content:
            continue
        vector_db.add_item(node_id, content, {
            "source": "graph_db",
            "importance": data.get("importance", 5)
        })

    print(f"동기화 완료: {len(memory_nodes)}개 메모리")


def main():
    parser = argparse.ArgumentParser(description="Sync GraphDB memories into VectorDB embeddings")
    parser.add_argument("--graph-dir", default="data/graph_db", help="Graph DB directory")
    parser.add_argument("--vector-dir", default="data/vector_db", help="Vector DB directory")
    args = parser.parse_args()

    sync_graph_to_vector(args.graph_dir, args.vector_dir)


if __name__ == "__main__":
    main()
