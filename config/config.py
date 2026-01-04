import json
import os
from copy import deepcopy
from typing import Dict, Any, Optional

class Config:
    def __init__(self):
        # LM Studio 설정
        self.lm_studio = {
            "api_base": "http://localhost:1234/v1",
            "model_name": None
        }

        # 메모리 설정
        self.memory = {
            "short_term_size": 10,  # 단기 기억 대화 턴 수
            "max_entities_per_memory": 5,  # 메모리당 최대 엔티티 수
            "default_importance": 5  # 기본 중요도
        }

        # 임베딩 설정
        self.embedding = {
            "model_name": "all-MiniLM-L6-v2"
        }

        # 테스트 설정
        self.testing = {
            "interference_level": 100,
            "save_results": True
        }

        # NPC 설정
        self.npc = {
            "default_traits": {
                "friendly": 7,
                "helpful": 8,
                "curious": 6
            },
            "max_response_tokens": 1024  # 최대 응답 토큰 수
        }

    @staticmethod
    def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """중첩 딕셔너리 업데이트"""
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key] = Config._deep_update(base.get(key, {}), value)
            else:
                base[key] = value
        return base

    @staticmethod
    def load(settings_path: str = "config/settings.json") -> 'Config':
        """설정 로드 (settings.json + 환경변수 오버라이드)"""
        config = Config()

        # settings.json 로드
        if os.path.exists(settings_path):
            try:
                with open(settings_path, 'r', encoding='utf-8') as f:
                    file_settings = json.load(f)
                merged = Config._deep_update(deepcopy(config.__dict__), file_settings)
                config.__dict__.update(merged)
            except Exception as e:
                print(f"[Config] Failed to load {settings_path}: {e}")

        # 환경변수 오버라이드
        api_base = os.environ.get("LM_STUDIO_API_BASE")
        model_name = os.environ.get("LM_STUDIO_MODEL_NAME")
        embedding_model = os.environ.get("EMBEDDING_MODEL_NAME")
        max_tokens = os.environ.get("NPC_MAX_RESPONSE_TOKENS")
        short_term_size = os.environ.get("MEMORY_SHORT_TERM_SIZE")

        if api_base:
            config.lm_studio["api_base"] = api_base
        if model_name:
            # "Auto-detect"는 None 처리
            config.lm_studio["model_name"] = None if model_name == "Auto-detect" else model_name
        if embedding_model:
            config.embedding["model_name"] = embedding_model
        if max_tokens:
            try:
                config.npc["max_response_tokens"] = int(max_tokens)
            except ValueError:
                pass
        if short_term_size:
            try:
                config.memory["short_term_size"] = int(short_term_size)
            except ValueError:
                pass

        return config
