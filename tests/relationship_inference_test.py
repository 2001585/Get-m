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

def generate_relationships():
    """테스트용 관계 정보 생성"""
    return [
        "John is friends with Mike",
        "Mike works at Acme Corporation",
        "Sarah is John's sister",
        "Tom is Mike's manager",
        "Acme Corporation is located in New York",
        "Sarah is a doctor",
        "John likes pizza",
        "Tom plays tennis with Sarah",
        "Mike is allergic to cats",
        "John owns a dog named Rex"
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

DEFAULT_INDIRECT_PROMPT = (
    "Use multi-hop reasoning over the known relationships. "
    "Answer with only the final entity or location. "
    "Do not add explanations."
)

def _resolve_indirect_prompt() -> str:
    override = os.environ.get("RELATIONSHIP_INDIRECT_PROMPT")
    if override is None:
        return DEFAULT_INDIRECT_PROMPT
    override = override.strip()
    if override == "" or override.lower() in {"none", "off", "0"}:
        return ""
    return override

def format_indirect_question(question: str) -> str:
    prompt = _resolve_indirect_prompt()
    if not prompt:
        return question
    return f"{prompt}\nQuestion: {question}"

def generate_relation_questions():
    """관계 추론 질문 생성"""
    # 직접 관계 (1-홉)
    direct = [
        ("Who is John friends with?", "Mike"),
        ("Where does Mike work?", "Acme Corporation"),
        ("Who is John's sister?", "Sarah"),
        ("Who is Mike's manager?", "Tom"),
        ("Where is Acme Corporation located?", "New York")
    ]
    
    # 간접 관계 (2-홉)
    indirect = [
        (format_indirect_question("What is Sarah's profession?"), "doctor"),
        (format_indirect_question("What does John's sister do for a living?"), "doctor"),
        (format_indirect_question("Who is Tom's tennis partner?"), "Sarah"),
        (format_indirect_question("Where does John's friend work?"), "Acme Corporation"),
        (format_indirect_question("What city does the company Mike works at located in?"), "New York")
    ]
    
    return direct, indirect

def evaluate_response(response, expected):
    """응답 평가"""
    expected_lower = expected.lower()
    response_lower = response.lower()
    
    # 예상 응답이 실제 응답에 포함되어 있는지 확인
    return expected_lower in response_lower

def run_relationship_inference_test(memory_type='getm', interference_level=30):
    """관계 추론 테스트 실행"""
    print(f"\n[테스트] {memory_type.upper()} 모델 - 관계 추론 테스트")
    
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
        background="A test agent for relationship inference evaluation."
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
    relationships = generate_relationships()
    interference = generate_interference(interference_level)
    direct_questions, indirect_questions = generate_relation_questions()
    
    # 1단계: 관계 정보 주입
    print("1단계: 관계 정보 주입")
    for i, rel in enumerate(relationships):
        try:
            message = f"Please remember this: {rel}"
            response = agent.respond(message)
            print(f"[{i+1}/{len(relationships)}] 주입: {rel}")
            time.sleep(0.5)  # 각 관계 주입 사이에 짧은 지연 추가
        except Exception as e:
            print(f"[오류] 관계 정보 주입 중 오류 발생: {str(e)}")
            time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 2단계: 간섭 주입 (작은 배치로 나누어 처리)
    print(f"\n2단계: 간섭 메시지 {interference_level}개 주입")
    batch_size = 10  # 한 번에 처리할 메시지 수
    
    for batch_idx in range(0, len(interference), batch_size):
        batch_end = min(batch_idx + batch_size, len(interference))
        batch = interference[batch_idx:batch_end]
        
        print(f"[진행률] 간섭 {batch_idx}-{batch_end}/{len(interference)}")
        
        # 배치 처리 전 잠시 휴식
        time.sleep(1)  
        
        for message in batch:
            try:
                response = agent.respond(message)
                time.sleep(0.2)  # 각 요청 사이에 짧은 지연 추가
            except Exception as e:
                print(f"[오류] 간섭 주입 중 오류 발생: {str(e)}")
                time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
        
        # 배치 처리 후 잠시 휴식
        time.sleep(2)
    
    # 3단계: 직접 관계 추론 평가
    print("\n3단계: 직접 관계(1-홉) 추론 평가")
    direct_correct = 0
    direct_results = []
    
    for i, (question, expected) in enumerate(direct_questions):
        try:
            start_time = time.time()
            response = agent.respond(question)
            end_time = time.time()
            
            is_correct = evaluate_response(response, expected)
            if is_correct:
                direct_correct += 1
                status = "✓"
            else:
                status = "✗"
                
            print(f"[{i+1}/{len(direct_questions)}] {status} 질문: {question}")
            print(f"    응답: {response}")
            print(f"    기대: {expected}")
            
            direct_results.append({
                "question": question,
                "expected": expected,
                "response": response,
                "correct": is_correct,
                "response_time": end_time - start_time
            })
            
            time.sleep(1)  # 각 질문 처리 사이에 지연 추가
        except Exception as e:
            print(f"[오류] 직접 관계 질문 처리 중 오류 발생: {str(e)}")
            direct_results.append({
                "question": question,
                "expected": expected,
                "response": "ERROR: " + str(e),
                "correct": False,
                "response_time": 0
            })
            time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 4단계: 간접 관계 추론 평가
    print("\n4단계: 간접 관계(2-홉) 추론 평가")
    indirect_correct = 0
    indirect_results = []
    
    for i, (question, expected) in enumerate(indirect_questions):
        try:
            start_time = time.time()
            response = agent.respond(question)
            end_time = time.time()
            
            is_correct = evaluate_response(response, expected)
            if is_correct:
                indirect_correct += 1
                status = "✓"
            else:
                status = "✗"
                
            print(f"[{i+1}/{len(indirect_questions)}] {status} 질문: {question}")
            print(f"    응답: {response}")
            print(f"    기대: {expected}")
            
            indirect_results.append({
                "question": question,
                "expected": expected,
                "response": response,
                "correct": is_correct,
                "response_time": end_time - start_time
            })
            
            time.sleep(1)  # 각 질문 처리 사이에 지연 추가
        except Exception as e:
            print(f"[오류] 간접 관계 질문 처리 중 오류 발생: {str(e)}")
            indirect_results.append({
                "question": question,
                "expected": expected,
                "response": "ERROR: " + str(e),
                "correct": False,
                "response_time": 0
            })
            time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
    
    # 유효한 결과만 고려하여 정확도 계산
    valid_direct = [r for r in direct_results if not r["response"].startswith("ERROR:")]
    valid_indirect = [r for r in indirect_results if not r["response"].startswith("ERROR:")]
    
    if valid_direct:
        direct_correct = sum(1 for r in valid_direct if r["correct"])
        direct_accuracy = direct_correct / len(valid_direct)
    else:
        direct_accuracy = 0
        
    if valid_indirect:
        indirect_correct = sum(1 for r in valid_indirect if r["correct"])
        indirect_accuracy = indirect_correct / len(valid_indirect)
    else:
        indirect_accuracy = 0
        
    total_correct = direct_correct + indirect_correct
    total_questions = len(valid_direct) + len(valid_indirect)
    
    if total_questions > 0:
        total_accuracy = total_correct / total_questions
    else:
        total_accuracy = 0
    
    print("\n===== 결과 요약 =====")
    print(f"직접 관계(1-홉) 정확도: {direct_accuracy:.2f} ({direct_correct}/{len(valid_direct)})")
    print(f"간접 관계(2-홉) 정확도: {indirect_accuracy:.2f} ({indirect_correct}/{len(valid_indirect)})")
    print(f"전체 정확도: {total_accuracy:.2f} ({total_correct}/{total_questions})")
    
    return {
        "model": memory_type,
        "direct_accuracy": direct_accuracy,
        "direct_correct": direct_correct,
        "direct_total": len(valid_direct),
        "indirect_accuracy": indirect_accuracy,
        "indirect_correct": indirect_correct,
        "indirect_total": len(valid_indirect),
        "total_accuracy": total_accuracy,
        "total_correct": total_correct,
        "total_questions": total_questions,
        "direct_results": direct_results,
        "indirect_results": indirect_results
    }

def main():
    """모든 모델 테스트"""
    results = {}
    
    models = ['base', 'vector', 'tim', 'getm']
    for model in models:
        try:
            # 간섭 메시지 수를 30으로 줄임
            result = run_relationship_inference_test(model, interference_level=30)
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
            print(f"{model.upper()} 모델:")
            print(f"  - 직접 관계(1-홉): {result['direct_accuracy']:.2f}")
            print(f"  - 간접 관계(2-홉): {result['indirect_accuracy']:.2f}")
            print(f"  - 전체 정확도: {result['total_accuracy']:.2f}")
    
    # 결과 저장
    try:
        import json
        from datetime import datetime
        
        # 결과 저장 디렉토리
        os.makedirs("results", exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_file = f"results/relationship_inference_{timestamp}.json"
        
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
