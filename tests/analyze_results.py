import os
import sys
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib as mpl
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Use default fonts to avoid missing glyph warnings
mpl.rcParams['axes.unicode_minus'] = False

def load_latest_results():
    """results 디렉토리에서 최신 결과 파일 로드"""
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
    os.makedirs(results_dir, exist_ok=True)
    
    # 각 모델별 최신 결과 파일 찾기
    models = {
        'base': None,
        'vector': None,
        'tim': None,
        'getm': None
    }
    
    # 최신 파일 찾기
    for model in models.keys():
        pattern = os.path.join(results_dir, f"{model}_results_*.json")
        files = glob.glob(pattern)
        
        if files:
            # 타임스탬프 기준 정렬
            latest_file = max(files, key=os.path.getmtime)
            print(f"{model.upper()} results file: {os.path.basename(latest_file)}")
            
            try:
                with open(latest_file, 'r', encoding='utf-8') as f:
                    models[model] = json.load(f)
            except Exception as e:
                print(f"[error] {model} results load failed: {str(e)}")
        else:
            print(f"[warn] Missing results for {model.upper()}")
    
    return models

def analyze_memory_retention(results):
    """기억 보존 테스트 결과 분석"""
    print("\n===== Memory Retention Results =====")
    
    # 모델별 정확도 추출
    models = []
    scores = []
    
    for model_name, model_data in results.items():
        if model_data and 'memory_retention' in model_data and model_data['memory_retention']:
            accuracy = model_data['memory_retention']['accuracy']
            correct = model_data['memory_retention'].get('correct', 0)
            total = model_data['memory_retention'].get('total', 0)
            
            models.append(model_name.upper())
            scores.append(accuracy)
            
            print(f"{model_name.upper()}: accuracy {accuracy:.2f} ({correct}/{total})")
        else:
            print(f"{model_name.upper()}: no results")
    
    return models, scores

def analyze_relationship_inference(results):
    """관계 추론 테스트 결과 분석"""
    print("\n===== Relationship Inference Results =====")
    
    # 모델별 정확도 추출
    models = []
    direct_scores = []
    indirect_scores = []
    
    for model_name, model_data in results.items():
        if model_data and 'relationship_inference' in model_data and model_data['relationship_inference']:
            ri_data = model_data['relationship_inference']
            direct_acc = ri_data.get('direct_accuracy', 0)
            indirect_acc = ri_data.get('indirect_accuracy', 0)
            total_acc = ri_data.get('total_accuracy', 0)
            
            models.append(model_name.upper())
            direct_scores.append(direct_acc)
            indirect_scores.append(indirect_acc)
            
            print(f"{model_name.upper()}:")
            print(f"  - direct (1-hop): {direct_acc:.2f}")
            print(f"  - indirect (2-hop): {indirect_acc:.2f}")
            print(f"  - total accuracy: {total_acc:.2f}")
        else:
            print(f"{model_name.upper()}: no results")
    
    return models, direct_scores, indirect_scores

def analyze_conflict_resolution(results):
    """충돌 해결 테스트 결과 분석"""
    print("\n===== Conflict Resolution Results =====")
    
    # 모델별 일관성 점수 추출
    models = []
    consistency_scores = []
    normalized_scores = []
    
    for model_name, model_data in results.items():
        if model_data and 'conflict_resolution' in model_data and model_data['conflict_resolution']:
            cr_data = model_data['conflict_resolution']
            consistency = cr_data.get('avg_consistency', 0)
            normalized = cr_data.get('normalized_score', 0)
            
            models.append(model_name.upper())
            consistency_scores.append(consistency)
            normalized_scores.append(normalized)
            
            print(f"{model_name.upper()}: consistency {consistency:.2f}/5 (normalized: {normalized:.2f})")
        else:
            print(f"{model_name.upper()}: no results")
    
    return models, consistency_scores, normalized_scores

def create_comparison_plots(results):
    """비교 그래프 생성"""
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../results'))
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. 기억 보존 그래프
    mr_models, mr_scores = analyze_memory_retention(results)
    
    if mr_models:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(mr_models))
        ax.bar(x, mr_scores, width=0.6, color='blue', alpha=0.7)
        ax.set_title('Memory Retention Accuracy by Model', fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(mr_models, fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=14)
        ax.set_ylim(0, 1)
        
        # 값 표시
        for i, v in enumerate(mr_scores):
            ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=12)
        
        plt.tight_layout()
        fig_path = os.path.join(results_dir, f"memory_retention_comparison_{timestamp}.png")
        plt.savefig(fig_path, dpi=300)
        print(f"\nSaved memory retention chart: {fig_path}")
        plt.close()
    
    # 2. 관계 추론 그래프
    ri_models, direct_scores, indirect_scores = analyze_relationship_inference(results)
    
    if ri_models:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(ri_models))
        width = 0.35
        
        bar1 = ax.bar(x - width/2, direct_scores, width, label='Direct (1-hop)', color='green', alpha=0.7)
        bar2 = ax.bar(x + width/2, indirect_scores, width, label='Indirect (2-hop)', color='orange', alpha=0.7)
        
        ax.set_title('Relationship Inference Accuracy by Model', fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(ri_models, fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=14)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=12)
        
        # 값 표시
        for i, v in enumerate(direct_scores):
            ax.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center', fontsize=10)
        for i, v in enumerate(indirect_scores):
            ax.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center', fontsize=10)
        
        plt.tight_layout()
        fig_path = os.path.join(results_dir, f"relationship_inference_comparison_{timestamp}.png")
        plt.savefig(fig_path, dpi=300)
        print(f"Saved relationship inference chart: {fig_path}")
        plt.close()
    
    # 3. 충돌 해결 그래프
    cr_models, cr_scores, _ = analyze_conflict_resolution(results)
    
    if cr_models:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(cr_models))
        ax.bar(x, cr_scores, width=0.6, color='purple', alpha=0.7)
        ax.set_title('Conflict Resolution Consistency by Model', fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(cr_models, fontsize=12)
        ax.set_ylabel('Consistency (1-5)', fontsize=14)
        ax.set_ylim(0, 5)
        
        # 값 표시
        for i, v in enumerate(cr_scores):
            ax.text(i, v + 0.1, f"{v:.2f}", ha='center', fontsize=12)
        
        plt.tight_layout()
        fig_path = os.path.join(results_dir, f"conflict_resolution_comparison_{timestamp}.png")
        plt.savefig(fig_path, dpi=300)
        print(f"Saved conflict resolution chart: {fig_path}")
        plt.close()
    
    # 4. 종합 결과 방사형 그래프
    model_names = list(results.keys())
    valid_models = []
    
    # 유효한 결과가 있는 모델만 선택
    data = []
    for model in model_names:
        model_data = results[model]
        if not model_data:
            continue
            
        # 세 가지 테스트 결과가 모두 있는지 확인
        mr_data = model_data.get('memory_retention')
        ri_data = model_data.get('relationship_inference')
        cr_data = model_data.get('conflict_resolution')
        
        if mr_data and ri_data and cr_data:
            valid_models.append(model.upper())
            
            # 각 테스트 결과 값 추출
            retention = mr_data['accuracy']
            relation_direct = ri_data['direct_accuracy']
            relation_indirect = ri_data['indirect_accuracy']
            consistency = cr_data['normalized_score']  # 이미 0-1 범위로 정규화됨
            
            data.append([retention, relation_direct, relation_indirect, consistency])
    
    if valid_models:
        # 방사형 그래프 생성
        categories = ['Memory retention', 'Direct relation', 'Indirect relation', 'Conflict resolution']
        N = len(categories)
        
        # 각도 계산
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # 폐곡선 만들기
        
        # 그래프 설정
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        # 각 카테고리별 축 설정
        plt.xticks(angles[:-1], categories, fontsize=14)
        
        # Y축 범위 설정
        ax.set_ylim(0, 1)
        
        # 각 모델별 데이터 플롯
        colors = ['blue', 'green', 'red', 'purple']
        for i, (model, model_data) in enumerate(zip(valid_models, data)):
            # 데이터를 폐곡선으로 만들기
            values = model_data.copy()
            values += values[:1]
            
            # 데이터 플롯
            ax.plot(angles, values, linewidth=2, label=model, color=colors[i % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])
        
        # 그리드 설정
        ax.set_rgrids([0.2, 0.4, 0.6, 0.8], angle=345)
        
        # 제목 및 범례
        plt.title('Overall Model Comparison', fontsize=16)
        plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=12)
        
        plt.tight_layout()
        fig_path = os.path.join(results_dir, f"memory_models_comparison_radar_{timestamp}.png")
        plt.savefig(fig_path, dpi=300)
        print(f"Saved radar chart: {fig_path}")
        plt.close()
    
    return True

def main():
    print("=" * 50)
    print("Memory model results analysis")
    print("=" * 50)
    
    # 최신 결과 로드
    results = load_latest_results()
    
    # 결과가 없는 경우
    if not any(results.values()):
        print("[error] No results to analyze.")
        return
    
    # 결과 분석 및 그래프 생성
    create_comparison_plots(results)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[심각한 오류] 분석 중 예외 발생: {str(e)}")
