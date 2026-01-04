import os
import sys
import argparse
from flask import Flask
from flask_cors import CORS
from core.llm.lm_studio_client import LMStudioClient
from core.memory.graph_store import GraphMemoryStore
from core.memory.memory_manager import MemoryManager
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from config.config import Config
from api.routes import api_bp

def create_app():
    """Flask 애플리케이션 생성"""
    flask_app = Flask(__name__)
    CORS(flask_app)  # 개발용 CORS 설정
    
    # API 블루프린트 등록
    flask_app.register_blueprint(api_bp)
    
    return flask_app

def main():
    parser = argparse.ArgumentParser(description='Memory-Enhanced NPC')
    parser.add_argument('--test', action='store_true', help='Run memory test')
    parser.add_argument('--chat', action='store_true', help='Start interactive chat')
    parser.add_argument('--server', action='store_true', help='Start API server')
    args = parser.parse_args()
    
    # 설정 로드
    config = Config.load()
    
    # LLM 클라이언트 생성
    llm = LMStudioClient(
        api_base=config.lm_studio["api_base"],
        model_name=config.lm_studio.get("model_name")
    )
    
    if args.test:
        print("Running memory test...")
        from tests.quick_memory_test import run_memory_test
        accuracy = run_memory_test()
        print(f"Test completed with accuracy: {accuracy:.2f}")
        
    elif args.chat:
        print("Starting interactive chat...")
        from examples.simple_chat import main as chat_main
        chat_main()
    
    elif args.server:
        print("Starting API server...")
        app = create_app()
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=True)
        
    else:
        print("Please specify --test, --chat, or --server")
        parser.print_help()

if __name__ == "__main__":
    main()
