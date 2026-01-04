from flask import Blueprint, request, jsonify
from core.llm.lm_studio_client import LMStudioClient
from core.memory.getm_memory import GETMMemory
from core.npc.persona import Persona
from core.npc.npc_agent import NPCAgent
from config.config import Config

# API 블루프린트 생성
api_bp = Blueprint('api', __name__, url_prefix='/api')

# 전역 변수
config = Config.load()
llm = LMStudioClient(
    api_base=config.lm_studio["api_base"],
    model_name=config.lm_studio.get("model_name")
)
agents = {}  # NPC 에이전트 저장소

@api_bp.route('/health', methods=['GET'])
def health_check():
    """서버 상태 확인"""
    return jsonify({
        "status": "ok", 
        "version": "0.1.0"
    })

@api_bp.route('/npc/create', methods=['POST'])
def create_npc():
    """NPC 생성"""
    data = request.json
    
    # 필수 필드 확인
    if not all(key in data for key in ['npc_id', 'name', 'traits', 'background']):
        return jsonify({"error": "필수 필드가 누락되었습니다"}), 400
    
    npc_id = data['npc_id']
    
    # 이미 존재하는 NPC 확인
    if npc_id in agents:
        return jsonify({"error": f"ID가 '{npc_id}'인 NPC가 이미 존재합니다"}), 409
    
    # 페르소나 생성
    persona = Persona(
        name=data['name'],
        traits=data['traits'],
        background=data['background']
    )
    
    # 메모리 생성 (GET-M 기본 사용)
    memory = GETMMemory(
        llm=llm,
        model_name=config.embedding.get("model_name", "all-MiniLM-L6-v2"),
        data_dir=f"data/graph_db/{npc_id}"
    )
    
    # NPC 에이전트 생성
    npc = NPCAgent(
        npc_id=npc_id,
        llm=llm,
        memory=memory,
        persona=persona,
        max_response_tokens=config.npc.get("max_response_tokens")
    )
    
    # 에이전트 저장
    agents[npc_id] = npc
    
    return jsonify({
        "status": "success", 
        "npc_id": npc_id, 
        "name": data['name']
    })

@api_bp.route('/npc/<npc_id>/chat', methods=['POST'])
def chat_with_npc(npc_id):
    """NPC와 대화"""
    # NPC 존재 확인
    if npc_id not in agents:
        return jsonify({"error": f"ID가 '{npc_id}'인 NPC를 찾을 수 없습니다"}), 404
    
    data = request.json
    if 'message' not in data:
        return jsonify({"error": "메시지가 누락되었습니다"}), 400
    
    user_message = data['message']
    context = data.get('context', {})
    
    # NPC 응답 생성
    npc = agents[npc_id]
    response = npc.respond(user_message, context)
    
    return jsonify({
        "npc_id": npc_id,
        "response": response
    })

@api_bp.route('/npc/<npc_id>/memories', methods=['GET'])
def get_npc_memories(npc_id):
    """NPC 기억 조회"""
    # NPC 존재 확인
    if npc_id not in agents:
        return jsonify({"error": f"ID가 '{npc_id}'인 NPC를 찾을 수 없습니다"}), 404
    
    # 쿼리 파라미터
    query = request.args.get('query', '')
    limit = int(request.args.get('limit', 10))
    
    # 기억 검색
    npc = agents[npc_id]
    
    # 메모리 시스템에 따라 다른 방식으로 기억 검색
    if hasattr(npc, 'memory') and npc.memory:
        memories = npc.memory.get_relevant_memories(query, limit)
    elif hasattr(npc, 'memory_manager') and npc.memory_manager:
        memories = npc.memory_manager.retrieve_relevant_memories(npc_id, query, limit)
    else:
        memories = []
    
    # 응답 데이터 구성
    memory_data = []
    for memory in memories:
        memory_item = {
            "id": memory.get("id", "unknown"),
            "content": memory.get("content", ""),
            "importance": memory.get("importance", 5),
            "created_at": memory.get("created_at", "")
        }
        memory_data.append(memory_item)
    
    return jsonify({
        "npc_id": npc_id,
        "memories": memory_data
    })

@api_bp.route('/npc/<npc_id>', methods=['DELETE'])
def delete_npc(npc_id):
    """NPC 삭제"""
    # NPC 존재 확인
    if npc_id not in agents:
        return jsonify({"error": f"ID가 '{npc_id}'인 NPC를 찾을 수 없습니다"}), 404
    
    # 에이전트 제거
    del agents[npc_id]
    
    return jsonify({
        "status": "success", 
        "message": f"ID가 '{npc_id}'인 NPC가 삭제되었습니다"
    })

@api_bp.route('/npc/list', methods=['GET'])
def list_npcs():
    """NPC 목록 조회"""
    npc_list = []
    for npc_id, agent in agents.items():
        # 메모리 카운트 계산 방식 결정
        if hasattr(agent, 'memory') and agent.memory:
            if hasattr(agent.memory, 'memory_graph'):
                memory_count = len(agent.memory.memory_graph.nodes)
            elif hasattr(agent.memory, 'memories'):
                memory_count = len(agent.memory.memories)
            else:
                memory_count = 0
        elif hasattr(agent, 'memory_manager') and agent.memory_manager:
            memory_count = len(agent.memory_manager.graph_store.memory_graph.nodes)
        else:
            memory_count = 0
            
        npc_info = {
            "npc_id": npc_id,
            "name": agent.persona.name if agent.persona else "Unknown",
            "memory_count": memory_count
        }
        npc_list.append(npc_info)
    
    return jsonify({
        "npcs": npc_list
    })

# 메모리 모델 비교 API
@api_bp.route('/experiment/compare', methods=['POST'])
def compare_memory_models():
    """메모리 모델 비교 실험"""
    data = request.json
    
    if not all(key in data for key in ['facts', 'interference', 'questions']):
        return jsonify({"error": "필수 필드가 누락되었습니다"}), 400
    
    facts = data['facts']
    interference = data['interference']
    questions = data['questions']
    
    # 각 모델별 테스트 실행
    from tests.compare_models import run_model_comparison
    results = run_model_comparison(facts, interference, questions)
    
    return jsonify(results)
