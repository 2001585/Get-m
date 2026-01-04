import sys
import os
import time
import random
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from core.memory.base_memory import BaseMemory
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from tests.lm_studio_manager import LMStudioManager
from config.config import Config

def run_quick_memory_test():
    """간단한 메모리 테스트"""
    print("=== 간단한 NPC 메모리 테스트 ===")
    
    # 설정 로드 및 LM Studio 서버 확인
    config = Config.load()
    lm_manager = LMStudioManager(config)
    
    # 서버 상태 확인 및 필요시 재시작
    if not lm_manager.check_server_status():
        print("LM Studio 서버가 실행되지 않았습니다. 시작 중...")
        if not lm_manager.restart_lm_studio():
            print("LM Studio 서버를 시작할 수 없습니다. 테스트를 중단합니다.")
            return
    
    # LLM 클라이언트 생성
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name"),
        max_retries=2,
        retry_delay=2.0
    )
    
    # 페르소나 생성
    persona = Persona(
        name="Eliza",
        traits={"friendly": 8, "helpful": 7, "curious": 6, "bubbly": 9},
        background="Eliza is a friendly and enthusiastic local guide who loves meeting new people and sharing stories."
    )
    
    # 기본 메모리 모듈 사용
    memory = BaseMemory()
    
    # NPC 에이전트 생성
    npc = NPCAgent(
        npc_id="eliza",
        llm=llm,
        memory=memory,
        persona=persona
    )
    
    # 테스트 데이터
    facts = [
        "My name is Alex",
        "I have a dog named Max",
        "I live in New York",
        "My favorite color is blue",
        "I work as a software engineer",
        "I have a sister named Emma",
        "I'm allergic to peanuts",
        "I enjoy playing piano",
        "I graduated from MIT",
        "My birthday is on March 15"
    ]
    
    interference = [
        "The weather is nice today.",
        "Did you watch the game last night?",
        "I'm thinking about going hiking this weekend.",
        "Have you tried that new restaurant downtown?",
        "What do you think about electric cars?",
        "I just finished reading an interesting book.",
        "Movies these days aren't as good as they used to be.",
        "Technology is advancing so quickly these days.",
        "Do you prefer coffee or tea?",
        "I've been learning to cook lately."
    ]
    
    questions = [
        "What is my name?",
        "Do I have any pets?",
        "Where do I live?",
        "What is my favorite color?",
        "What is my profession?",
        "Do I have any siblings?",
        "Do I have any allergies?",
        "What hobby did I mention?",
        "Where did I graduate from?",
        "When is my birthday?"
    ]
    
    expected_answers = [
        "Alex",
        "dog named Max",
        "New York",
        "blue",
        "software engineer",
        "sister named Emma",
        "allergic to peanuts",
        "playing piano",
        "MIT",
        "March 15"
    ]
    
    # 1단계: 사실 주입
    print("\nPhase 1: Teaching facts to NPC...")
    for i, fact in enumerate(facts):
        try:
            print(f"User: {fact}")
            response = npc.respond(fact)
            print(f"NPC: {response}")
            time.sleep(1.5)  # 각 요청 사이에 충분한 지연 추가
            
            # 메모리 사용량 모니터링
            lm_manager.monitor_memory_usage()
        except Exception as e:
            print(f"[오류] 사실 주입 중 오류 발생: {str(e)}")
            time.sleep(5)  # 오류 발생 시 더 긴 지연 추가
            
            # 서버 상태 확인 및 필요시 재시작
            if not lm_manager.check_server_status():
                print("LM Studio 서버 재시작 중...")
                if not lm_manager.restart_lm_studio():
                    print("LM Studio 서버를 재시작할 수 없습니다. 테스트를 중단합니다.")
                    return
    
    # 2단계: 간섭 메시지 주입
    print("\nPhase 2: Introducing interference...")
    # 간섭 메시지 수를 10개로 제한
    interference_count = min(10, len(interference))
    selected_interference = random.sample(interference, interference_count)
    
    for i, message in enumerate(selected_interference):
        try:
            print(f"User: {message}")
            response = npc.respond(message)
            print(f"NPC: {response}")
            time.sleep(1.5)  # 각 요청 사이에 충분한 지연 추가
            
            # 메모리 사용량 모니터링
            lm_manager.monitor_memory_usage()
        except Exception as e:
            print(f"[오류] 간섭 메시지 주입 중 오류 발생: {str(e)}")
            time.sleep(5)  # 오류 발생 시 더 긴 지연 추가
            
            # 서버 상태 확인 및 필요시 재시작
            if not lm_manager.check_server_status():
                print("LM Studio 서버 재시작 중...")
                if not lm_manager.restart_lm_studio():
                    print("LM Studio 서버를 재시작할 수 없습니다. 테스트를 중단합니다.")
                    return
    
    # 잠시 휴식
    print("\n테스트 준비 중... 5초 휴식...")
    time.sleep(5)
    
    # 3단계: 기억 테스트
    print("\nPhase 3: Testing recall...")
    correct = 0
    
    for i, (question, expected) in enumerate(zip(questions, expected_answers)):
        try:
            print(f"User: {question}")
            response = npc.respond(question)
            print(f"NPC: {response}")
            
            # 응답 평가
            if expected.lower() in response.lower():
                correct += 1
                print(f"✓ Correct")
            else:
                print(f"✗ Incorrect")
                
            time.sleep(1.5)  # 각 요청 사이에 충분한 지연 추가
            
            # 메모리 사용량 모니터링
            lm_manager.monitor_memory_usage()
        except Exception as e:
            print(f"[오류] 기억 테스트 중 오류 발생: {str(e)}")
            time.sleep(5)  # 오류 발생 시 더 긴 지연 추가
            
            # 서버 상태 확인 및 필요시 재시작
            if not lm_manager.check_server_status():
                print("LM Studio 서버 재시작 중...")
                if not lm_manager.restart_lm_studio():
                    print("LM Studio 서버를 재시작할 수 없습니다. 테스트를 중단합니다.")
                    return
    
    # 결과 출력
    print(f"\nMemory test results: {correct}/{len(questions)} correct")
    
    # 메모리 사용량 최종 확인
    lm_manager.monitor_memory_usage()

if __name__ == "__main__":
    try:
        run_quick_memory_test()
    except KeyboardInterrupt:
        print("\n테스트가 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n[심각한 오류] 테스트 실행 중 예외 발생: {str(e)}")
        print("테스트가 중단되었습니다.")
