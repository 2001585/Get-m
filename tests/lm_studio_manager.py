import os
import sys
import time
import json
import subprocess
import requests
import psutil
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.config import Config

class LMStudioManager:
    """LM Studio 서버 관리 클래스"""
    
    def __init__(self, config=None, log_file=None):
        self.config = config or Config.load()
        self.api_base = self._normalize_api_base(self.config.lm_studio["api_base"])
        self.restart_attempts = 0
        self.max_restart_attempts = 3
        self.process = None
        
        # 로그 파일 설정
        self.log_file = log_file
        if not self.log_file:
            results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
            os.makedirs(results_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_file = os.path.join(results_dir, f"lm_studio_manager_{timestamp}.log")

    @staticmethod
    def _normalize_api_base(api_base: str) -> str:
        base = api_base.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base
    
    def log_message(self, message):
        """메시지 로깅"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_line = f"[{timestamp}] {message}\n"
        
        print(log_line.strip())
        
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_line)
        except Exception as e:
            print(f"로그 저장 실패: {str(e)}")
    
    def check_server_status(self):
        """LM Studio 서버 상태 확인"""
        try:
            response = requests.get(f"{self.api_base}/models")
            return response.status_code == 200
        except:
            return False
    
    def find_lm_studio_process(self):
        """실행 중인 LM Studio 프로세스 찾기"""
        for proc in psutil.process_iter(['pid', 'name']):
            try:
                if 'lm-studio' in proc.info['name'].lower():
                    return proc
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        return None
    
    def restart_lm_studio(self):
        """LM Studio 재시작"""
        self.restart_attempts += 1
        if self.restart_attempts > self.max_restart_attempts:
            self.log_message(f"최대 재시작 시도 횟수({self.max_restart_attempts})를 초과했습니다. 수동 개입이 필요합니다.")
            return False
        
        self.log_message(f"LM Studio 재시작 시도 ({self.restart_attempts}/{self.max_restart_attempts})...")
        
        # 기존 프로세스 종료
        lm_studio_proc = self.find_lm_studio_process()
        if lm_studio_proc:
            try:
                lm_studio_proc.terminate()
                self.log_message(f"기존 LM Studio 프로세스(PID: {lm_studio_proc.pid}) 종료 중...")
                lm_studio_proc.wait(timeout=10)
                self.log_message("기존 프로세스 종료 완료")
            except Exception as e:
                self.log_message(f"프로세스 종료 중 오류 발생: {str(e)}")
        
        # 여기서는 LM Studio 경로를 하드코딩했지만, 실제로는 설정에서 가져와야 함
        # lm_studio_path = "C:\\Program Files\\LM Studio\\LM Studio.exe"
        
        # LM Studio CLI 지원이 제한적이므로, 여기서는 수동 실행을 안내
        self.log_message("""
LM Studio를 수동으로 다시 시작해주세요:
1. LM Studio 애플리케이션을 실행합니다.
2. 13B 모델을 선택합니다.
3. 'Local Server' 탭에서 'Start Server' 버튼을 클릭합니다.
4. 서버가 성공적으로 시작되면 아무 키나 눌러 테스트를 계속하세요.
        """)
        
        input("LM Studio가 다시 시작되면 Enter 키를 눌러주세요...")
        
        # 서버 상태 확인
        for i in range(10):
            if self.check_server_status():
                self.log_message("LM Studio 서버가 성공적으로 다시 시작되었습니다.")
                return True
            self.log_message(f"서버 상태 확인 중... ({i+1}/10)")
            time.sleep(2)
        
        self.log_message("LM Studio 서버를 재시작할 수 없습니다.")
        return False
    
    def monitor_memory_usage(self):
        """시스템 메모리 사용량 모니터링"""
        try:
            # LM Studio 프로세스 찾기
            lm_proc = self.find_lm_studio_process()
            if not lm_proc:
                return None
                
            # 메모리 사용량 계산
            memory_info = lm_proc.memory_info()
            memory_usage_gb = memory_info.rss / (1024 * 1024 * 1024)  # GB 단위로 변환
            
            # 시스템 전체 메모리 정보
            system_memory = psutil.virtual_memory()
            system_memory_total_gb = system_memory.total / (1024 * 1024 * 1024)
            system_memory_used_gb = system_memory.used / (1024 * 1024 * 1024)
            system_memory_percent = system_memory.percent
            
            memory_status = {
                "lm_studio_memory_gb": memory_usage_gb,
                "system_memory_total_gb": system_memory_total_gb,
                "system_memory_used_gb": system_memory_used_gb,
                "system_memory_percent": system_memory_percent
            }
            
            # 메모리 사용량이 과도하게 높은지 확인 (LM Studio가 4GB 이상 또는 시스템 메모리의 70% 이상 사용)
            is_memory_critical = (memory_usage_gb > 4.0) or (system_memory_percent > 70)
            
            if is_memory_critical:
                self.log_message(f"메모리 사용량 경고: LM Studio {memory_usage_gb:.2f}GB, 시스템 {system_memory_percent}%")
            
            return memory_status
            
        except Exception as e:
            self.log_message(f"메모리 모니터링 실패: {str(e)}")
            return None
    
    def wait_for_server(self, timeout=60):
        """서버가 준비될 때까지 대기"""
        self.log_message("LM Studio 서버 상태 확인 중...")
        
        start_time = time.time()
        while (time.time() - start_time) < timeout:
            if self.check_server_status():
                self.log_message("LM Studio 서버가 준비되었습니다.")
                return True
            
            self.log_message("서버 준비 대기 중...")
            time.sleep(3)
        
        self.log_message(f"서버 대기 시간 초과: {timeout}초")
        return False
    
    def check_and_restart_if_needed(self):
        """서버 상태 확인 및 필요시 재시작"""
        if not self.check_server_status():
            self.log_message("LM Studio 서버가 응답하지 않습니다. 재시작을 시도합니다.")
            return self.restart_lm_studio()
        
        # 메모리 사용량 모니터링
        memory_status = self.monitor_memory_usage()
        if memory_status and memory_status.get("system_memory_percent", 0) > 85:
            self.log_message("시스템 메모리 사용량이 너무 높습니다. 재시작을 권장합니다.")
            
            # 사용자에게 재시작 여부 확인
            if input("서버를 재시작하시겠습니까? (y/n): ").lower() == 'y':
                return self.restart_lm_studio()
        
        return True
        
# 테스트 코드
if __name__ == "__main__":
    manager = LMStudioManager()
    
    print("LM Studio 서버 관리자 테스트")
    print("=" * 50)
    
    # 서버 상태 확인
    if manager.check_server_status():
        print("LM Studio 서버가 실행 중입니다.")
        
        # 메모리 모니터링
        memory_status = manager.monitor_memory_usage()
        if memory_status:
            print(f"LM Studio 메모리 사용량: {memory_status['lm_studio_memory_gb']:.2f}GB")
            print(f"시스템 메모리 사용률: {memory_status['system_memory_percent']}%")
    else:
        print("LM Studio 서버가 실행 중이 아닙니다.")
        
        # 서버 재시작
        if input("서버 재시작을 시도하시겠습니까? (y/n): ").lower() == 'y':
            if manager.restart_lm_studio():
                print("서버가 성공적으로 재시작되었습니다.")
            else:
                print("서버 재시작에 실패했습니다.") 
