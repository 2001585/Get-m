from typing import Dict, List, Any, Optional

class LLMInterface:
    """LLM 인터페이스 기본 클래스"""
    
    def generate_response(self, prompt: str, temperature: float = 0.7,
                         max_tokens: int = 2048, stop: List[str] = None,
                         response_format: Optional[Dict[str, Any]] = None) -> str:
        """프롬프트에 대한 응답 생성"""
        raise NotImplementedError
    
    def generate_insights(self, context: str) -> List[str]:
        """문맥에서 통찰력 추출"""
        raise NotImplementedError
    
    def function_call(self, prompt: str, functions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """함수 호출 형식의 응답 생성"""
        raise NotImplementedError
