import requests
import json
import time
import logging
from typing import Dict, List, Any, Optional
from utils.json_utils import parse_json_safely
from .llm_interface import LLMInterface

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("lm_studio_client.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("LMStudioClient")

class LMStudioClient(LLMInterface):
    def __init__(self, api_base: str = "http://localhost:1234/v1", 
                 model_name: Optional[str] = None,
                 timeout: int = 60,
                 max_retries: int = 3,
                 retry_delay: float = 2.0):
        self.api_base = self._normalize_api_base(api_base)
        self.model_name = None if model_name in ["", None, "Auto-detect"] else model_name
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._supports_response_format = True
        self.headers = {
            "Content-Type": "application/json"
        }
        logger.info(f"LMStudioClient initialized with API base: {self.api_base}")

    @staticmethod
    def _normalize_api_base(api_base: str) -> str:
        """api_base가 /v1 없이 들어오면 자동 보정"""
        base = api_base.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base
        
    def generate_response(self, prompt: str, temperature: float = 0.7,
                         max_tokens: int = 1024, stop: List[str] = None,
                         response_format: Optional[Dict[str, Any]] = None) -> str:
        """LM Studio를 통해 프롬프트에 대한 응답 생성"""
        use_chat = response_format is not None
        endpoint = f"{self.api_base}/chat/completions" if use_chat else f"{self.api_base}/completions"
        
        # 프롬프트 길이 확인
        if len(prompt) > 8192:
            logger.warning(f"프롬프트가 너무 깁니다: {len(prompt)} 글자. 자동 축소됩니다.")
            prompt = prompt[:8000] + "..."
            
        logger.info(f"요청 생성: 토큰 {max_tokens}, 온도 {temperature}")
        
        if use_chat:
            payload = {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a JSON-only generator. Output valid JSON only, no extra text."
                    },
                    {"role": "user", "content": prompt}
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False
            }
        else:
            payload = {
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False
            }

        if self.model_name:
            payload["model"] = self.model_name

        response_format_enabled = bool(response_format) and self._supports_response_format
        if response_format_enabled:
            payload["response_format"] = response_format
        
        if stop:
            payload["stop"] = stop
        
        # 최대 재시도 횟수만큼 시도
        for attempt in range(self.max_retries):
            try:
                logger.info(f"API 요청 시도 {attempt+1}/{self.max_retries}")
                
                response = requests.post(
                    endpoint, 
                    headers=self.headers,
                    data=json.dumps(payload),
                    timeout=self.timeout
                )
                
                # HTTP 오류 체크
                if response.status_code != 200:
                    error_msg = f"API 요청 오류(시도 {attempt+1}/{self.max_retries}): {response.status_code} {response.reason} for url: {endpoint}"
                    logger.error(error_msg)

                    if response.status_code == 400 and response_format_enabled and "response_format" in payload:
                        logger.warning("response_format 미지원 가능성. response_format 없이 재시도합니다...")
                        payload.pop("response_format", None)
                        response_format_enabled = False
                        self._supports_response_format = False
                        time.sleep(self.retry_delay)
                        continue
                    
                    # 마지막 시도가 아니면 재시도
                    if attempt < self.max_retries - 1:
                        logger.info(f"{self.retry_delay}초 후 재시도합니다...")
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        return f"Error: {response.status_code} {response.reason}"
                
                # 정상 응답 처리
                result = response.json()
                logger.info(f"응답 받음: {str(result)[:100]}...")
                
                if "choices" in result and len(result["choices"]) > 0:
                    choice = result["choices"][0]
                    if "text" in choice:
                        response_text = choice["text"].strip()
                    elif "message" in choice and isinstance(choice["message"], dict):
                        response_text = choice["message"].get("content", "").strip()
                    else:
                        response_text = ""
                    
                    # 응답이 지시문 형태인지 확인 (예: "Please respond as ...")
                    if response_text.startswith("Note:") or response_text.startswith("Please ") or response_text.startswith("Example"):
                        logger.warning(f"응답이 지시문 형태입니다: {response_text[:50]}...")
                        
                        # 더 간단한 프롬프트로 재시도
                        if attempt < self.max_retries - 1 and not response_format:
                            logger.info("응답 형식 수정을 위해 프롬프트 단순화 후 재시도합니다...")
                            # 프롬프트에서 지시문 부분 제거 시도
                            simple_prompt = "Please provide a direct answer: " + prompt.split(":")[-1]
                            payload["prompt"] = simple_prompt
                            time.sleep(self.retry_delay)
                            continue

                    # JSON 응답이 기대되는 경우 파싱 검증
                    if response_format and response_format.get("type") == "json_object":
                        parsed = parse_json_safely(response_text)
                        if parsed is None and attempt < self.max_retries - 1:
                            logger.warning("JSON 파싱 실패. JSON 전용 지시로 재시도합니다...")
                            if use_chat:
                                payload["messages"] = [
                                    {
                                        "role": "system",
                                        "content": "You are a JSON-only generator. Output valid JSON only, no extra text."
                                    },
                                    {
                                        "role": "user",
                                        "content": "Return only valid JSON. No explanation, no markdown.\n" + prompt
                                    }
                                ]
                            else:
                                payload["prompt"] = (
                                    "Return only valid JSON. No explanation, no markdown.\n"
                                    + prompt
                                )
                            time.sleep(self.retry_delay)
                            continue
                    
                    return response_text
                else:
                    error_msg = "Error: 응답에서 텍스트를 찾을 수 없습니다"
                    logger.error(error_msg)
                    logger.error(f"전체 응답: {json.dumps(result)}")
                    return error_msg
                    
            except requests.exceptions.RequestException as e:
                error_msg = f"API 요청 예외(시도 {attempt+1}/{self.max_retries}): {str(e)}"
                logger.error(error_msg)
                
                # 마지막 시도가 아니면 재시도
                if attempt < self.max_retries - 1:
                    logger.info(f"{self.retry_delay}초 후 재시도합니다...")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    return f"Error: {str(e)}"
            
            except Exception as e:
                error_msg = f"예상치 못한 오류(시도 {attempt+1}/{self.max_retries}): {str(e)}"
                logger.error(error_msg)
                
                # 마지막 시도가 아니면 재시도
                if attempt < self.max_retries - 1:
                    logger.info(f"{self.retry_delay}초 후 재시도합니다...")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    return f"Error: {str(e)}"
        
        # 모든 재시도 실패
        logger.error("모든 재시도 실패")
        return "Error: 모든 재시도 실패"
