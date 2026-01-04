import os
import sys
import time
import subprocess
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def run_test_script(script_name, description):
    """테스트 스크립트 실행"""
    print("\n" + "=" * 50)
    print(f"{description} 실행 중...")
    print("=" * 50)
    
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    start_time = time.time()
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    end_time = time.time()
    
    duration = end_time - start_time
    
    if result.returncode == 0:
        print(f"\n{description} 성공! (소요 시간: {duration:.2f}초)")
        print(result.stdout)
        return True
    else:
        print(f"\n{description} 실패! (소요 시간: {duration:.2f}초)")
        print("오류 내용:")
        print(result.stderr)
        return False

def run_all_tests():
    """모든 테스트 실행"""
    print("=" * 50)
    print("메모리 모델 전체 테스트 시작")
    print(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    
    tests = [
        ("run_base_test.py", "Base 메모리 모델 테스트"),
        ("run_vector_test.py", "Vector 메모리 모델 테스트"),
        ("run_tim_test.py", "TiM(사후 사고) 메모리 모델 테스트"),
        ("run_getm_test.py", "GET-M(그래프 기반 사후 사고) 메모리 모델 테스트")
    ]
    
    # 결과 저장 디렉토리
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
    os.makedirs(results_dir, exist_ok=True)
    
    # 로그 파일 설정
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(results_dir, f"all_tests_log_{timestamp}.txt")
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"메모리 모델 전체 테스트 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
    
    results = {}
    for script, description in tests:
        try:
            print(f"\n테스트 시작: {description}")
            success = run_test_script(script, description)
            results[script] = success
            
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"{description}: {'성공' if success else '실패'}\n")
            
            # 테스트 사이에 충분한 휴식
            print(f"\n다음 테스트 전 LLM 서버 휴식 중 (30초)...")
            time.sleep(30)
            
        except Exception as e:
            print(f"[오류] {description} 실행 중 예외 발생: {str(e)}")
            results[script] = False
            
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"{description}: 오류 - {str(e)}\n")
    
    # 결과 분석
    print("\n모든 테스트 완료. 결과 분석 중...")
    try:
        analysis_success = run_test_script("analyze_results.py", "테스트 결과 분석")
        results["analyze_results.py"] = analysis_success
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"테스트 결과 분석: {'성공' if analysis_success else '실패'}\n\n")
            f.write(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    except Exception as e:
        print(f"[오류] 결과 분석 중 예외 발생: {str(e)}")
        results["analyze_results.py"] = False
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"테스트 결과 분석: 오류 - {str(e)}\n\n")
            f.write(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 최종 결과 출력
    success_count = sum(1 for success in results.values() if success)
    total_count = len(results)
    
    print("\n" + "=" * 50)
    print(f"전체 테스트 결과: {success_count}/{total_count} 성공")
    print(f"로그 파일: {log_file}")
    print("=" * 50)
    
    return results

if __name__ == "__main__":
    try:
        run_all_tests()
    except KeyboardInterrupt:
        print("\n테스트가 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n[심각한 오류] 테스트 실행 중 예외 발생: {str(e)}") 