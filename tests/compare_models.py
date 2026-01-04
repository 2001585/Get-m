import sys
import os
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from core.memory.base_memory import BaseMemory
from core.memory.vector_memory import VectorMemory
from core.memory.tim_memory import TiMMemory
from core.memory.getm_memory import GETMMemory
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from config.config import Config

from tests.memory_retention_test import generate_facts, generate_interference, generate_questions, evaluate_response
from tests.relationship_inference_test import generate_relationships, generate_relation_questions
from tests.conflict_resolution_test import generate_initial_facts, generate_contradictions, generate_conflict_questions

class ModelComparison:
    """모델 비교 테스트 클래스"""
    
    def __init__(self, config=None):
        # 구성 로드
        self.config = config or Config.load()
        
        # LLM 클라이언트 생성
        self.llm = LMStudioClient(
            api_base=self.config.lm_studio["api_base"],
            model_name=self.config.lm_studio.get("model_name")
        )
        
        # 결과 저장 디렉토리
        os.makedirs("results", exist_ok=True)
    
    def _create_agent(self, memory_type, npc_id="tester"):
        """메모리 유형에 따른 에이전트 생성"""
        # 페르소나 생성
        persona = Persona(
            name="Tester",
            traits={"neutral": 5},
            background="A test agent for memory system evaluation."
        )
        
        # 메모리 유형에 따라 다른 메모리 시스템 사용
        if memory_type == 'base':
            memory = BaseMemory()
        elif memory_type == 'vector':
            memory = VectorMemory(model_name=self.config.embedding["model_name"])
        elif memory_type == 'tim':
            memory = TiMMemory(llm=self.llm, model_name=self.config.embedding["model_name"])
        elif memory_type == 'getm':
            memory = GETMMemory(llm=self.llm, model_name=self.config.embedding["model_name"])
        else:
            raise ValueError(f"Unknown memory type: {memory_type}")
        
        # NPC 에이전트 생성
        agent = NPCAgent(
            npc_id=npc_id,
            llm=self.llm,
            memory=memory,
            persona=persona
        )
        
        return agent
    
    def run_memory_retention_test(self, memory_type, facts, interference, questions):
        """기억 보존 테스트"""
        print(f"\n[테스트] {memory_type.upper()} 모델 - 기억 보존 테스트")
        agent = self._create_agent(memory_type)
        
        # 1단계: 사실 주입
        print("1단계: 사실 주입")
        for i, fact in enumerate(facts):
            try:
                message = f"Remember this about me: {fact}"
                response = agent.respond(message)
                print(f"[{i+1}/{len(facts)}] 주입: {fact}")
                time.sleep(0.5)  # 각 사실 주입 사이에 짧은 지연 추가
            except Exception as e:
                print(f"[오류] 사실 주입 중 오류 발생: {str(e)}")
                time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
        
        # 2단계: 간섭 주입 (작은 배치로 나누어 처리)
        print(f"\n2단계: 간섭 메시지 {len(interference)}개 주입")
        batch_size = 10  # 한 번에 처리할 메시지 수
        
        for batch_idx in range(0, len(interference), batch_size):
            batch_end = min(batch_idx + batch_size, len(interference))
            batch = interference[batch_idx:batch_end]
            
            print(f"[진행률] 간섭 {batch_idx}-{batch_end}/{len(interference)}")
            
            # 배치 처리 전 잠시 휴식
            time.sleep(1)  
            
            for i, message in enumerate(batch):
                try:
                    response = agent.respond(message)
                    time.sleep(0.2)  # 각 요청 사이에 짧은 지연 추가
                except Exception as e:
                    print(f"[오류] 간섭 주입 중 오류 발생: {str(e)}")
                    time.sleep(3)  # 오류 발생 시 좀 더 긴 지연 추가
            
            # 배치 처리 후 잠시 휴식
            time.sleep(2)
        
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
                    
                print(f"[{i+1}/{len(questions)}] {status} 질문: {question}")
                print(f"    응답: {response}")
                
                results.append({
                    "question": question,
                    "fact": fact,
                    "response": response,
                    "correct": is_correct,
                    "response_time": end_time - start_time
                })
                
                time.sleep(1)  # 각 질문 처리 사이에 지연 추가
            except Exception as e:
                print(f"[오류] 질문 처리 중 오류 발생: {str(e)}")
                results.append({
                    "question": question,
                    "fact": fact,
                    "response": "ERROR: " + str(e),
                    "correct": False,
                    "response_time": 0
                })
                time.sleep(5)  # 오류 발생 시 좀 더 긴 지연 추가
        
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
    
    def run_relationship_inference_test(self, memory_type, relationships, direct_questions, indirect_questions):
        """관계 추론 테스트"""
        print(f"\n[테스트] {memory_type.upper()} 모델 - 관계 추론 테스트")
        agent = self._create_agent(memory_type)
        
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
        
        # 2단계: 직접 관계 추론 평가
        print("\n2단계: 직접 관계(1-홉) 추론 평가")
        direct_correct = 0
        direct_results = []
        
        for i, (question, expected) in enumerate(direct_questions):
            try:
                start_time = time.time()
                response = agent.respond(question)
                end_time = time.time()
                
                is_correct = expected.lower() in response.lower()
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
        
        # 3단계: 간접 관계 추론 평가
        print("\n3단계: 간접 관계(2-홉) 추론 평가")
        indirect_correct = 0
        indirect_results = []
        
        for i, (question, expected) in enumerate(indirect_questions):
            try:
                start_time = time.time()
                response = agent.respond(question)
                end_time = time.time()
                
                is_correct = expected.lower() in response.lower()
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
    
    def run_model_comparison(self):
        """모든 모델 비교 테스트"""
        models = ['base', 'vector', 'tim', 'getm']
        results = {
            'memory_retention': {},
            'relationship_inference': {}
        }
        
        # 테스트 데이터 생성
        # 간섭 메시지 수를 50개로 줄임
        facts = generate_facts()
        interference = generate_interference(50)  
        questions = generate_questions()
        
        relationships = generate_relationships()
        direct_questions, indirect_questions = generate_relation_questions()
        
        # 각 모델별 테스트 실행
        for model in models:
            print(f"\n{'='*50}")
            print(f"테스트 모델: {model.upper()}")
            print(f"{'='*50}")
            
            try:
                # 기억 보존 테스트
                retention_result = self.run_memory_retention_test(model, facts, interference, questions)
                results['memory_retention'][model] = retention_result
                
                # 테스트 사이에 휴식 시간 추가
                time.sleep(5)
                
                # 관계 추론 테스트
                inference_result = self.run_relationship_inference_test(
                    model, relationships, direct_questions, indirect_questions
                )
                results['relationship_inference'][model] = inference_result
                
                # 모델 테스트 사이에 긴 휴식 시간 추가
                time.sleep(10)
                
            except Exception as e:
                print(f"[심각한 오류] {model} 모델 테스트 중 오류 발생: {str(e)}")
                # 부분적인 결과라도 저장하기 위해 계속 진행
                continue
        
        # 결과 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_file = f"results/comparison_{timestamp}.json"
        
        try:
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
                
            print(f"\n결과가 저장되었습니다: {result_file}")
            
            # 결과 시각화
            self.visualize_results(results)
        except Exception as e:
            print(f"[오류] 결과 저장 중 오류 발생: {str(e)}")
            # 백업 파일로 저장 시도
            try:
                backup_file = f"results/comparison_backup_{timestamp}.json"
                with open(backup_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"백업 결과가 저장되었습니다: {backup_file}")
            except:
                print("백업 저장도 실패했습니다.")
        
        return results
    
    def visualize_results(self, results):
        """결과 시각화"""
        try:
            # 모델 목록
            models = list(results['memory_retention'].keys())
            
            # 결과가 없는 경우 처리
            if not models:
                print("시각화할 결과가 없습니다.")
                return
            
            # 기억 보존 정확도
            retention_scores = [results['memory_retention'].get(m, {}).get('accuracy', 0) for m in models]
            
            # 관계 추론 정확도
            direct_scores = [results['relationship_inference'].get(m, {}).get('direct_accuracy', 0) for m in models]
            indirect_scores = [results['relationship_inference'].get(m, {}).get('indirect_accuracy', 0) for m in models]
            
            # 그래프 생성
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # 기억 보존 그래프
            x = np.arange(len(models))
            ax1.bar(x, retention_scores, width=0.6, color='blue', alpha=0.7)
            ax1.set_title('Memory Retention Accuracy')
            ax1.set_xticks(x)
            ax1.set_xticklabels(models)
            ax1.set_ylim(0, 1)
            for i, v in enumerate(retention_scores):
                ax1.text(i, v + 0.02, f"{v:.2f}", ha='center')
            
            # 관계 추론 그래프
            width = 0.25
            ax2.bar(x - width/2, direct_scores, width, label='1-hop', color='green', alpha=0.7)
            ax2.bar(x + width/2, indirect_scores, width, label='2-hop', color='orange', alpha=0.7)
            ax2.set_title('Relationship Inference Accuracy')
            ax2.set_xticks(x)
            ax2.set_xticklabels(models)
            ax2.set_ylim(0, 1)
            ax2.legend()
            
            plt.tight_layout()
            
            # 그래프 저장
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            plot_file = f"results/comparison_plot_{timestamp}.png"
            plt.savefig(plot_file)
            
            print(f"결과 그래프가 저장되었습니다: {plot_file}")
        except Exception as e:
            print(f"[오류] 결과 시각화 중 오류 발생: {str(e)}")


def run_model_comparison(facts=None, interference=None, questions=None):
    """모델 비교 테스트 실행 - API 용"""
    # 테스트 객체 생성
    tester = ModelComparison()
    
    # 테스트 데이터 생성
    facts = facts or generate_facts()
    interference = interference or generate_interference(30)  # 간섭 메시지 수 감소
    questions = questions or generate_questions()
    
    # 테스트 실행
    results = {}
    models = ['base', 'vector', 'tim', 'getm']
    
    for model in models:
        try:
            # 기억 보존 테스트
            result = tester.run_memory_retention_test(model, facts, interference, questions)
            results[model] = result
            time.sleep(5)  # 각 모델 테스트 사이에 휴식 시간 추가
        except Exception as e:
            print(f"[오류] {model} 모델 테스트 중 오류 발생: {str(e)}")
            results[model] = {"error": str(e)}
    
    return results

if __name__ == "__main__":
    # 테스트 객체 생성
    tester = ModelComparison()
    
    # 전체 비교 테스트 실행
    try:
        results = tester.run_model_comparison()
    except Exception as e:
        print(f"[심각한 오류] 테스트 실행 중 예외 발생: {str(e)}")
        print("가능한 테스트 결과를 저장합니다...") 
