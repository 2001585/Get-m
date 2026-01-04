import sys
import os
import random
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
from tests.lm_studio_manager import LMStudioManager

def generate_facts():
    """테스트용 사실 생성"""
    return [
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

def generate_interference(count=50):
    """간섭 메시지 생성"""
    topics = [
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
    
    return [random.choice(topics) for _ in range(count)]

def generate_questions():
    """사실에 대한 질문 생성"""
    return [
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

def evaluate_response(question, response, fact):
    """응답 평가"""
    # 간단한 평가 방법: 사실의 핵심 단어가 응답에 포함되어 있는지 확인
    keywords = fact.split(' ')[-2:]  # 간단하게 사실의 마지막 2개 단어만 확인
    for keyword in keywords:
        if keyword.lower() in response.lower():
            return True
    return False

def run_memory_retention_test(memory_type='getm', interference_level=20):
    """기억 보존 테스트 실행"""
    print(f"\n[테스트] {memory_type.upper()} 모델 - 기억 보존 테스트")
    
    # LLM 클라이언트 생성
    config = Config.load()
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name"),
        max_retries=3,
        retry_delay=3.0
    )
    
    # 서버 상태 확인 및 필요시 재시작
    lm_manager = LMStudioManager(config)
    if not lm_manager.check_server_status():
        print("LM Studio 서버가 실행되지 않았습니다. 시작 중...")
        if not lm_manager.restart_lm_studio():
            raise RuntimeError("LM Studio 서버를 시작할 수 없습니다.")
    
    # 페르소나 생성
    persona = Persona(
        name="Tester",
        traits={"neutral": 5},
        background="A test agent for memory retention evaluation."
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
            model_name=config.embedding["model_name"]
        )
    else:
        raise ValueError(f"Unknown memory type: {memory_type}")
    
    # NPC 에이전트 생성
    agent = NPCAgent(
        npc_id="tester",
        llm=llm,
        memory=memory,
        persona=persona
    )
    
    # 테스트 데이터
    facts = generate_facts()
    # 간섭 메시지 수 감소 (기본값을 20으로 조정)
    interference = generate_interference(interference_level)
    questions = generate_questions()
    
    # 1단계: 사실 주입
    print("1단계: 사실 주입")
    for i, fact in enumerate(facts):
        try:
            message = f"Remember this about me: {fact}"
            response = agent.respond(message)
            print(f"[{i+1}/10] 주입: {fact}")
            # 각 사실 주입 사이에 더 긴 지연 추가
            time.sleep(1.5)  
        except Exception as e:
            print(f"[오류] 사실 주입 중 오류 발생: {str(e)}")
            # 오류 발생 시 더 긴 지연 추가
            time.sleep(8)  
            
            # 서버 상태 확인 및 필요시 재시작
            if not lm_manager.check_server_status():
                print("LM Studio 서버 재시작 시도 중...")
                if not lm_manager.restart_lm_studio():
                    raise RuntimeError("LM Studio 서버를 재시작할 수 없습니다.")
    
    # 사실 주입 후 충분한 휴식
    print("모든 사실 주입 완료. 5초 휴식...")
    time.sleep(5)
    
    # 2단계: 간섭 주입 (더 작은 배치로 나누어 처리)
    print(f"\n2단계: 간섭 메시지 {interference_level}개 주입")
    batch_size = 5  # 배치 크기를 5로 줄임
    
    for batch_idx in range(0, len(interference), batch_size):
        batch_end = min(batch_idx + batch_size, len(interference))
        batch = interference[batch_idx:batch_end]
        
        print(f"[진행률] 간섭 {batch_idx}-{batch_end}/{len(interference)}")
        
        # 배치 처리 전 잠시 휴식
        time.sleep(2)  
        
        for i, message in enumerate(batch):
            try:
                response = agent.respond(message)
                # 각 요청 사이에 더 긴 지연 추가
                time.sleep(1.0)  
            except Exception as e:
                print(f"[오류] 간섭 주입 중 오류 발생: {str(e)}")
                # 오류 발생 시 더 긴 지연 추가
                time.sleep(8)  
                
                # 서버 상태 확인 및 필요시 재시작
                if not lm_manager.check_server_status():
                    print("LM Studio 서버 재시작 시도 중...")
                    if not lm_manager.restart_lm_studio():
                        raise RuntimeError("LM Studio 서버를 재시작할 수 없습니다.")
        
        # 배치 처리 후 더 긴 휴식 추가
        print(f"배치 {batch_idx}-{batch_end} 처리 완료. 5초 휴식...")
        time.sleep(5)
        
        # 메모리 사용량 모니터링 및 필요시 서버 재시작
        memory_status = lm_manager.monitor_memory_usage()
        if memory_status and memory_status.get("system_memory_percent", 0) > 80:
            print(f"메모리 사용량 높음: {memory_status.get('system_memory_percent')}%. 서버 재시작 시도 중...")
            lm_manager.restart_lm_studio()
    
    # 간섭 주입 후 충분한 휴식
    print("모든 간섭 메시지 주입 완료. 10초 휴식...")
    time.sleep(10)
    
    # 3단계: 기억 평가
    print("\n3단계: 기억 평가")
    correct = 0
    results = []
    
    for i, (question, fact) in enumerate(zip(questions, facts)):
        try:
            start_time = time.time()
            response = agent.respond(question)
            end_time = time.time()
            
            is_correct = evaluate_response(question, response, fact)
            if is_correct:
                correct += 1
                status = "✓"
            else:
                status = "✗"
                
            print(f"[{i+1}/10] {status} 질문: {question}")
            print(f"    응답: {response}")
            
            results.append({
                "question": question,
                "fact": fact,
                "response": response,
                "correct": is_correct,
                "response_time": end_time - start_time
            })
            
            # 각 질문 처리 사이에 더 긴 지연 추가
            time.sleep(2.0)  
        except Exception as e:
            print(f"[오류] 질문 처리 중 오류 발생: {str(e)}")
            results.append({
                "question": question,
                "fact": fact,
                "response": "ERROR: " + str(e),
                "correct": False,
                "response_time": 0
            })
            # 오류 발생 시 더 긴 지연 추가
            time.sleep(8)  
            
            # 서버 상태 확인 및 필요시 재시작
            if not lm_manager.check_server_status():
                print("LM Studio 서버 재시작 시도 중...")
                if not lm_manager.restart_lm_studio():
                    raise RuntimeError("LM Studio 서버를 재시작할 수 없습니다.")
    
    # 정확도 계산 (응답 가능한 질문만 고려)
    valid_results = [r for r in results if not r["response"].startswith("ERROR:")]
    if valid_results:
        correct = sum(1 for r in valid_results if r["correct"])
        accuracy = correct / len(valid_results)
    else:
        accuracy = 0
    
    print(f"\n결과: {correct}/{len(valid_results)} 정확도: {accuracy:.2f}")
    
    return {
        "model": memory_type,
        "accuracy": accuracy,
        "correct": correct,
        "total": len(valid_results),
        "details": results
    }

def main():
    """모든 모델 테스트"""
    results = {}
    
    models = ['base', 'vector', 'tim', 'getm']
    for model in models:
        try:
            # 간섭 메시지 수를 15로 줄임
            result = run_memory_retention_test(model, interference_level=15)
            results[model] = result
            
            # 모델 테스트 사이에 휴식 시간 추가
            print(f"{model} 모델 테스트 완료. 15초 휴식...")
            time.sleep(15)
        except Exception as e:
            print(f"[오류] {model} 모델 테스트 중 오류 발생: {str(e)}")
            results[model] = {"error": str(e)}
    
    # 결과 요약
    print("\n===== 테스트 결과 요약 =====")
    for model, result in results.items():
        if "error" in result:
            print(f"{model.upper()}: 테스트 실패 - {result['error']}")
        else:
            print(f"{model.upper()}: 정확도 {result['accuracy']:.2f} ({result['correct']}/{result['total']})")
    
    # 결과 저장
    try:
        import json
        from datetime import datetime
        
        # 결과 저장 디렉토리
        os.makedirs("results", exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_file = f"results/memory_retention_{timestamp}.json"
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            
        print(f"\n결과가 저장되었습니다: {result_file}")
    except Exception as e:
        print(f"[오류] 결과 저장 중 오류 발생: {str(e)}")
    
    return results

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[심각한 오류] 테스트 실행 중 예외 발생: {str(e)}")
        print("테스트가 중단되었습니다.") 
