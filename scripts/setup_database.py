import sys
import os
import json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from database.vector_db import VectorDB
from database.graph_db import GraphDB
from config.config import Config

def setup_vector_db():
    """벡터 데이터베이스 초기화"""
    print("벡터 데이터베이스 초기화 중...")
    config = Config.load()
    
    # 데이터 디렉토리 생성
    data_dir = "data/vector_db"
    os.makedirs(data_dir, exist_ok=True)
    
    # 데이터베이스 객체 생성
    db = VectorDB(model_name=config.embedding["model_name"], data_dir=data_dir)
    
    # 기존 데이터 초기화
    db.clear_db()
    
    print(f"벡터 데이터베이스가 초기화되었습니다: {data_dir}")
    return db

def setup_graph_db():
    """그래프 데이터베이스 초기화"""
    print("그래프 데이터베이스 초기화 중...")
    
    # 데이터 디렉토리 생성
    data_dir = "data/graph_db"
    os.makedirs(data_dir, exist_ok=True)
    
    # 데이터베이스 객체 생성
    db = GraphDB(data_dir=data_dir)
    
    # 기존 데이터 초기화
    db.clear_db()
    
    print(f"그래프 데이터베이스가 초기화되었습니다: {data_dir}")
    return db

def setup_data_directories():
    """필요한 데이터 디렉토리 생성"""
    directories = [
        "data",
        "data/vector_db", 
        "data/graph_db",
        "results",
        "results/figures"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"디렉토리 생성: {directory}")

def create_config_file():
    """설정 파일 생성"""
    config_file = "config/settings.json"
    
    # 기본 설정값
    default_settings = {
        "lm_studio": {
            "api_base": "http://localhost:1234/v1",
            "model_name": "Auto-detect"
        },
        "memory": {
            "short_term_size": 10,
            "max_entities_per_memory": 5,
            "default_importance": 5
        },
        "embedding": {
            "model_name": "all-MiniLM-L6-v2"
        },
        "testing": {
            "interference_level": 100,
            "save_results": True
        }
    }
    
    # 설정 파일 저장
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(default_settings, f, ensure_ascii=False, indent=2)
    
    print(f"설정 파일이 생성되었습니다: {config_file}")

def main():
    """데이터베이스 및 환경 설정"""
    print("환경 설정을 시작합니다...")
    
    # 데이터 디렉토리 생성
    setup_data_directories()
    
    # 설정 파일 생성
    create_config_file()
    
    # 데이터베이스 초기화
    vector_db = setup_vector_db()
    graph_db = setup_graph_db()
    
    print("환경 설정이 완료되었습니다.")

if __name__ == "__main__":
    main()
