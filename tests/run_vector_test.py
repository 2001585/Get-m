import sys
import os
import json
import time
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.llm.lm_studio_client import LMStudioClient
from memory_retention_test import run_memory_retention_test
from relationship_inference_test import run_relationship_inference_test
from conflict_resolution_test import run_conflict_resolution_test
from config.config import Config

def run_vector_model_tests():
    """Vector 메모리 모델만 테스트"""
    print("=" * 50)
    print("Vector 메모리 모델 테스트 시작")
    print("=" * 50)
    
    # 결과 저장소
    results = {
        'model': 'vector',
        'memory_retention': None,
        'relationship_inference': None,
        'conflict_resolution': None
    }
    
    # 결과 저장 디렉토리
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(results_dir, f"vector_test_log_{timestamp}.txt")
    
    # 로그 파일 설정
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"Vector 메모리 모델 테스트 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
    
    # 테스트 1: 기억 보존 테스트
    print("\n1. 기억 보존 테스트 시작")
    try:
        # 간섭 메시지 수를 15으로 더 줄임 (Vector는 더 조심)
        retention_result = run_memory_retention_test('vector', interference_level=15)
        results['memory_retention'] = retention_result
        
        # 로그 저장
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("1. 기억 보존 테스트 결과\n")
            f.write(f"정확도: {retention_result['accuracy']:.2f}\n")
            f.write(f"정답 수: {retention_result['correct']}/{retention_result['total']}\n\n")
        
        # 중간 결과 저장
        save_results(results, results_dir, f"vector_partial_results_{timestamp}.json")
        
        # 테스트 간 충분한 휴식
        print("기억 보존 테스트 후 LLM 서버 휴식 중 (20초)...")
        time.sleep(20)
        
    except Exception as e:
        error_msg = f"기억 보존 테스트 중 오류 발생: {str(e)}"
        print(f"[오류] {error_msg}")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[오류] {error_msg}\n\n")
    
    # 테스트 2: 관계 추론 테스트
    print("\n2. 관계 추론 테스트 시작")
    try:
        # 간섭 메시지 수를 15으로 더 줄임 (Vector는 더 조심)
        inference_result = run_relationship_inference_test('vector', interference_level=15)
        results['relationship_inference'] = inference_result
        
        # 로그 저장
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("2. 관계 추론 테스트 결과\n")
            f.write(f"직접 관계(1-홉) 정확도: {inference_result['direct_accuracy']:.2f}\n")
            f.write(f"간접 관계(2-홉) 정확도: {inference_result['indirect_accuracy']:.2f}\n")
            f.write(f"전체 정확도: {inference_result['total_accuracy']:.2f}\n\n")
        
        # 중간 결과 저장
        save_results(results, results_dir, f"vector_partial_results_{timestamp}.json")
        
        # 테스트 간 충분한 휴식
        print("관계 추론 테스트 후 LLM 서버 휴식 중 (20초)...")
        time.sleep(20)
        
    except Exception as e:
        error_msg = f"관계 추론 테스트 중 오류 발생: {str(e)}"
        print(f"[오류] {error_msg}")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[오류] {error_msg}\n\n")
    
    # 테스트 3: 충돌 해결 테스트
    print("\n3. 충돌 해결 테스트 시작")
    try:
        # Vector 모델 테스트는 간섭 메시지 수를 더 줄임
        conflict_result = run_conflict_resolution_test('vector')
        results['conflict_resolution'] = conflict_result
        
        # 로그 저장
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("3. 충돌 해결 테스트 결과\n")
            f.write(f"평균 일관성 점수: {conflict_result['avg_consistency']:.2f}/5\n")
            f.write(f"정규화 점수: {conflict_result['normalized_score']:.2f}\n\n")
        
    except Exception as e:
        error_msg = f"충돌 해결 테스트 중 오류 발생: {str(e)}"
        print(f"[오류] {error_msg}")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[오류] {error_msg}\n\n")
    
    # 최종 결과 저장
    result_file = os.path.join(results_dir, f"vector_results_{timestamp}.json")
    save_results(results, results_dir, f"vector_results_{timestamp}.json")
    
    print("\n테스트 완료!")
    print(f"결과가 저장되었습니다: {result_file}")
    print(f"로그가 저장되었습니다: {log_file}")
    
    return results, result_file

def save_results(results, results_dir, filename):
    """결과 저장"""
    result_path = os.path.join(results_dir, filename)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return result_path

if __name__ == "__main__":
    try:
        results, result_file = run_vector_model_tests()
        print(f"Vector 모델 테스트 결과가 '{result_file}'에 저장되었습니다.")
    except Exception as e:
        print(f"[심각한 오류] 테스트 실행 중 예외 발생: {str(e)}") 