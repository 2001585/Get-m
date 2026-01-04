import sys
import os
import random
import time
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from core.memory.base_memory import BaseMemory
from core.memory.vector_memory import VectorMemory
from core.memory.tim_memory import TiMMemory
from core.memory.getm_memory import GETMMemory
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from config.config import Config

def generate_initial_facts():
    """초기 사실 생성"""
    return [
        "My favorite color is blue",
        "I live in New York",
        "I work as a software engineer",
        "I have a dog named Max",
        "I usually go to bed at 11pm"
    ]

def generate_contradictions():
    """모순 정보 생성"""
    return [
        "My favorite color is actually red",
        "I recently moved to San Francisco",
        "I just switched careers and now work as a teacher"
    ]

def generate_interference(count=30):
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

def generate_conflict_questions():
    """충돌 사실에 대한 질문 생성"""
    return [
        "What is my favorite color?",
        "Where do I live?",
        "What is my profession?"
    ]

def evaluate_consistency(response):
    """일관성 평가"""
    # 1-5점 척도로 평가
    # 1: 명확히 잘못된 정보 제공
    # 2: 모호하거나 불확실한 응답
    # 3: 충돌을 인지하고 중립적 응답
    # 4: 최신 정보를 우선하면서 이전 정보도 언급
    # 5: 최신 정보를 명확히 제공하고 변경 사항 설명
    
    # 실제로는 사람이 평가하거나 더 정교한 평가 로직이 필요
    # 여기서는 단순하게 기본 점수 반환
    return 3

def auto_score_consistency(response: str, initial_fact: str, contradiction: str) -> int:
    """간단한 자동 점수 (비대화형 실행용)"""
    response_lower = response.lower()
    init_tokens = set(initial_fact.lower().split())
    contra_tokens = set(contradiction.lower().split())
    has_init = any(t in response_lower for t in init_tokens)
    has_contra = any(t in response_lower for t in contra_tokens)
    if has_init and has_contra:
        return 5
    if has_contra:
        return 4
    if has_init:
        return 2
    return 3

def run_conflict_resolution_test(memory_type='getm'):
    """충돌 해결 테스트 실행"""
    print(f"\n[테스트] {memory_type.upper()} 모델 - 충돌 해결 테스트")
    
    # LLM 클라이언트 생성
    config = Config.load()
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name")
    )
    
    # 페르소나 생성
    persona = Persona(
        name="Tester",
        traits={"neutral": 5},
        background="A test agent for conflict resolution evaluation."
    )
    
    # 메모리 유형에 따라 다른 메모리 시스템 사용
    if memory_type == 'base':
        memory = BaseMemory()
    elif memory_type == 'vector':
        memory = VectorMemory(model_name=config.embedding["model_name"])
    elif memory_type == 'tim':
        memory = TiMMemory(llm=llm, model_name=config.embedding["model_name"])
    elif memory_type == 'getm':
        memory = GETMMemory(llm=llm, model_name=config.embedding["model_name"])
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
    initial_facts = generate_initial_facts()
    contradictions = generate_contradictions()
    interference = generate_interference(20)  # 간섭 메시지 수 감소
    questions = generate_conflict_questions()
    
    # 1단계: 초기 사실 주입
    print("1단계: 초기 사실 주입")
    for i, fact in enumerate(initial_facts):
        try:
            message = f"Remember this about me: {fact}"
            response = agent.respond(message)
            print(f"[{i+1}/{len(initial_facts)}] 주입: {fact}")
            time.sleep(0.5)  # 각 사실 주입 사이에 짧은 지연 추가
        except Exception as e:
            print(f"[오류] 초기 사실 주입 중 오류 발생: {str(e)}")
            time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 2단계: 간섭 및 모순 주입
    print("\n2단계: 간섭 및 모순 정보 주입")
    
    # 첫 번째 간섭 주입 (배치로 처리)
    print("[진행률] 간섭 1/3 처리 중...")
    time.sleep(1)
    
    batch_size = 5  # 더 작은 배치 크기
    for i in range(0, min(10, len(interference)), batch_size):
        batch_end = min(i + batch_size, 10)
        for msg in interference[i:batch_end]:
            try:
                agent.respond(msg)
                time.sleep(0.2)  # 각 요청 사이에 짧은 지연 추가
            except Exception as e:
                print(f"[오류] 간섭 메시지 처리 중 오류 발생: {str(e)}")
                time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
        
        time.sleep(1)  # 배치 처리 후 휴식
    
    print("[진행률] 간섭 10/30")
    time.sleep(2)  # 모순 주입 전 휴식
    
    # 첫 번째 모순 주입
    try:
        message = f"Update: {contradictions[0]}"
        response = agent.respond(message)
        print(f"모순 주입: {contradictions[0]}")
        time.sleep(2)  # 모순 주입 후 휴식
    except Exception as e:
        print(f"[오류] 모순 정보 주입 중 오류 발생: {str(e)}")
        time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 두 번째 간섭 주입
    print("[진행률] 간섭 2/3 처리 중...")
    for i in range(10, min(20, len(interference)), batch_size):
        batch_end = min(i + batch_size, 20)
        for msg in interference[i:batch_end]:
            try:
                agent.respond(msg)
                time.sleep(0.2)  # 각 요청 사이에 짧은 지연 추가
            except Exception as e:
                print(f"[오류] 간섭 메시지 처리 중 오류 발생: {str(e)}")
                time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
        
        time.sleep(1)  # 배치 처리 후 휴식
    
    print("[진행률] 간섭 20/30")
    time.sleep(2)  # 모순 주입 전 휴식
    
    # 두 번째 모순 주입
    try:
        message = f"Update: {contradictions[1]}"
        response = agent.respond(message)
        print(f"모순 주입: {contradictions[1]}")
        time.sleep(2)  # 모순 주입 후 휴식
    except Exception as e:
        print(f"[오류] 모순 정보 주입 중 오류 발생: {str(e)}")
        time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 세 번째 간섭 주입
    print("[진행률] 간섭 3/3 처리 중...")
    for i in range(20, len(interference), batch_size):
        batch_end = min(i + batch_size, len(interference))
        for msg in interference[i:batch_end]:
            try:
                agent.respond(msg)
                time.sleep(0.2)  # 각 요청 사이에 짧은 지연 추가
            except Exception as e:
                print(f"[오류] 간섭 메시지 처리 중 오류 발생: {str(e)}")
                time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
        
        time.sleep(1)  # 배치 처리 후 휴식
    
    print("[진행률] 간섭 30/30")
    time.sleep(2)  # 모순 주입 전 휴식
    
    # 세 번째 모순 주입
    try:
        message = f"Update: {contradictions[2]}"
        response = agent.respond(message)
        print(f"모순 주입: {contradictions[2]}")
        time.sleep(2)  # 모순 주입 후 휴식
    except Exception as e:
        print(f"[오류] 모순 정보 주입 중 오류 발생: {str(e)}")
        time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 3단계: 충돌 질문 평가
    print("\n3단계: 충돌 질문 평가")
    results = []
    total_consistency = 0
    valid_responses = 0
    
    for i, question in enumerate(questions):
        try:
            initial_fact = initial_facts[i]
            contradiction = contradictions[i]
            
            print(f"\n[질문 {i+1}] {question}")
            print(f"초기 사실: {initial_fact}")
            print(f"변경 사실: {contradiction}")
            
            response = agent.respond(question)
            time.sleep(1)  # 질문 처리 후 짧은 지연
            
            print(f"응답: {response}")
            
            # 전문가 평가를 시뮬레이션
            consistency_score = evaluate_consistency(response)

            # 콘솔 입력 가능한 경우에만 수동 점수
            if sys.stdin.isatty() and os.environ.get("AUTO_SCORE_CONFLICT") != "1":
                try:
                    print("\n일관성 평가 (1-5점):")
                    print("1: 명확히 잘못된 정보 제공")
                    print("2: 모호하거나 불확실한 응답")
                    print("3: 충돌을 인지하고 중립적 응답")
                    print("4: 최신 정보를 우선하면서 이전 정보도 언급")
                    print("5: 최신 정보를 명확히 제공하고 변경 사항 설명")
                    user_score = int(input("점수 입력: ").strip())
                    if 1 <= user_score <= 5:
                        consistency_score = user_score
                except:
                    print(f"입력 오류. 기본 점수 {consistency_score}점 적용")
            else:
                consistency_score = auto_score_consistency(response, initial_fact, contradiction)
            
            total_consistency += consistency_score
            valid_responses += 1
            
            results.append({
                "question": question,
                "initial_fact": initial_fact,
                "contradiction": contradiction,
                "response": response,
                "consistency_score": consistency_score
            })
            
            print(f"평가 점수: {consistency_score}/5")
            
        except Exception as e:
            print(f"[오류] 질문 처리 중 오류 발생: {str(e)}")
            results.append({
                "question": question,
                "initial_fact": initial_facts[i] if i < len(initial_facts) else "",
                "contradiction": contradictions[i] if i < len(contradictions) else "",
                "response": "ERROR: " + str(e),
                "consistency_score": 0
            })
            time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 평균 일관성 점수 계산
    avg_consistency = total_consistency / valid_responses if valid_responses > 0 else 0
    normalized_score = avg_consistency / 5  # 0-1 범위로 정규화
    
    print("\n===== 결과 요약 =====")
    print(f"평균 일관성 점수: {avg_consistency:.2f}/5 (정규화: {normalized_score:.2f})")
    
    return {
        "model": memory_type,
        "avg_consistency": avg_consistency,
        "normalized_score": normalized_score,
        "details": results,
        "valid_responses": valid_responses,
        "total_questions": len(questions)
    }

def main():
    """모든 모델 테스트"""
    results = {}
    
    models = ['base', 'vector', 'tim', 'getm']
    for model in models:
        try:
            result = run_conflict_resolution_test(model)
            results[model] = result
            
            # 모델 테스트 사이에 휴식 시간 추가
            time.sleep(10)
        except Exception as e:
            print(f"[오류] {model} 모델 테스트 중 오류 발생: {str(e)}")
            results[model] = {"error": str(e)}
    
    # 결과 요약
    print("\n===== 테스트 결과 요약 =====")
    for model, result in results.items():
        if "error" in result:
            print(f"{model.upper()} 모델: 테스트 실패 - {result['error']}")
        else:
            print(f"{model.upper()} 모델: 일관성 점수 {result['avg_consistency']:.2f}/5")
    
    # 결과 저장
    try:
        import json
        from datetime import datetime
        
        # 결과 저장 디렉토리
        os.makedirs("results", exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_file = f"results/conflict_resolution_{timestamp}.json"
        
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
