import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from core.memory.graph_store import GraphMemoryStore
from core.memory.memory_manager import MemoryManager
from database.vector_db import VectorDB
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent

def main():
    # LLM 클라이언트 생성
    from config.config import Config
    config = Config.load()
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name")
    )
    
    # 그래프 저장소 생성
    graph_store = GraphMemoryStore(data_dir="data/graph_db/simple_chat")
    vector_db = VectorDB(data_dir="data/vector_db/simple_chat")
    
    # 메모리 매니저 생성
    memory_manager = MemoryManager(llm, graph_store, vector_db=vector_db)
    
    # 페르소나 생성
    persona = Persona(
        name="Sophia",
        traits={
            "friendly": 8, 
            "knowledgeable": 9, 
            "curious": 7, 
            "patient": 8
        },
        background="Sophia is an AI assistant with a passion for learning and helping others. She has expertise in many academic subjects and enjoys engaging conversations."
    )
    
    # NPC 에이전트 생성
    npc = NPCAgent(
        npc_id="sophia",
        llm=llm,
        memory_manager=memory_manager,
        persona=persona,
        max_response_tokens=config.npc.get("max_response_tokens")
    )
    
    # NPC 엔티티 추가
    graph_store.add_entity("sophia", "npc", {"name": "Sophia"})
    
    print("=" * 50)
    print("Memory-Enhanced NPC Chat")
    print("Type 'exit' to end the conversation")
    print("=" * 50)
    
    # 대화 루프
    while True:
        user_message = input("\nYou: ")
        if user_message.lower() == 'exit':
            break
            
        response = npc.respond(user_message)
        print(f"\nSophia: {response}")
        
        # 그래프 상태 출력 (디버깅용)
        print("\n[Debug] Current memory graph:")
        print(f"- Nodes: {len(graph_store.memory_graph.nodes)}")
        print(f"- Edges: {len(graph_store.memory_graph.edges)}")

if __name__ == "__main__":
    main()
