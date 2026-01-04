import sys
import os
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from core.memory.base_memory import BaseMemory
from core.memory.vector_memory import VectorMemory
from core.memory.tim_memory import TiMMemory
from core.memory.getm_memory import GETMMemory
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from config.config import Config

def create_agent_with_memory(memory_type='getm'):
    """메모리 유형에 따른 에이전트 생성"""
    config = Config.load()
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name")
    )
    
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
    
    # 메모리 유형에 따라 다른 메모리 시스템 사용
    if memory_type == 'base':
        memory = BaseMemory()
        
    elif memory_type == 'vector':
        memory = VectorMemory(model_name=config.embedding["model_name"])
        
    elif memory_type == 'tim':
        memory = TiMMemory(llm=llm, model_name=config.embedding["model_name"])
        
    elif memory_type == 'getm':
        memory = GETMMemory(
            llm=llm,
            model_name=config.embedding["model_name"],
            data_dir="data/graph_db/getm_demo"
        )
        
    else:
        raise ValueError(f"Unknown memory type: {memory_type}")
    
    # NPC 에이전트 생성
    npc = NPCAgent(
        npc_id="sophia",
        llm=llm,
        memory=memory,
        persona=persona,
        max_response_tokens=config.npc.get("max_response_tokens")
    )
    
    return npc

def run_demo_session(agent, session_name):
    """데모 세션 실행"""
    print("\n" + "=" * 50)
    print(f"SESSION: {session_name}")
    print("=" * 50)
    
    while True:
        user_message = input("\nYou: ")
        if user_message.lower() in ['exit', 'quit', 'bye']:
            break
            
        # 응답 생성
        response = agent.respond(user_message)
        print(f"\nSophia: {response}")
        
        # 대화 기억 처리 (agent 내부에서 처리)

def main():
    print("Memory-Enhanced NPC Demo")
    print("=" * 50)
    print("이 데모는 서로 다른 메모리 시스템을 사용한 NPC 에이전트를 테스트합니다.")
    print("다음 메모리 유형 중 하나를 선택하세요:")
    print("1. 기본 메모리 (Base) - 대화 이력만 사용")
    print("2. 벡터 메모리 (Vector) - 벡터 임베딩 기반 기억")
    print("3. 사후 사고 메모리 (TiM) - 사후 사고 메커니즘")
    print("4. GET-M 메모리 - 그래프 기반 사후 사고 통합 모델")
    print("=" * 50)
    
    choice = input("선택 (1-4): ").strip()
    
    memory_types = {
        '1': 'base',
        '2': 'vector',
        '3': 'tim',
        '4': 'getm'
    }
    
    if choice not in memory_types:
        print("잘못된 선택입니다. 기본값(GET-M)으로 설정합니다.")
        choice = '4'
    
    # 선택한 메모리 유형으로 에이전트 생성
    memory_type = memory_types[choice]
    agent = create_agent_with_memory(memory_type)
    
    # 세션 1 - 기본 정보 수집
    run_demo_session(agent, "Session 1 - Getting to know each other")
    
    print("\n[시스템] 1시간 후...\n")
    time.sleep(1)  # 실제로는 1초만 대기 (데모용)
    
    # 세션 2 - 이전 대화 회상
    run_demo_session(agent, "Session 2 - Recalling previous conversations")
    
    print("\n[시스템] 1주일 후...\n")
    time.sleep(1)
    
    # 세션 3 - 장기 기억 테스트
    run_demo_session(agent, "Session 3 - Testing long-term memory")
    
    print("\n데모가 종료되었습니다. 감사합니다!")

if __name__ == "__main__":
    main()
