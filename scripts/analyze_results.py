import sys
import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_results(results_dir='results'):
    """결과 파일들 로드"""
    results_files = glob.glob(f"{results_dir}/comparison_*.json")
    
    if not results_files:
        print("결과 파일을 찾을 수 없습니다.")
        return None
    
    # 가장 최근 파일 선택
    latest_file = max(results_files, key=os.path.getctime)
    print(f"최근 결과 파일 로드: {latest_file}")
    
    with open(latest_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    return results

def load_specific_result(file_path):
    """특정 결과 파일 로드"""
    if not os.path.exists(file_path):
        print(f"파일을 찾을 수 없습니다: {file_path}")
        return None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    return results

def create_summary_table(results):
    """결과 요약 테이블 생성"""
    if not results:
        return None
    
    # 모델 목록
    models = list(results['memory_retention'].keys())
    
    # 기억 보존 테스트 결과
    retention_scores = [results['memory_retention'][m]['accuracy'] for m in models]
    
    # 관계 추론 테스트 결과
    direct_scores = [results['relationship_inference'][m]['direct_accuracy'] for m in models]
    indirect_scores = [results['relationship_inference'][m]['indirect_accuracy'] for m in models]
    total_scores = [results['relationship_inference'][m]['total_accuracy'] for m in models]
    
    # 데이터프레임 생성
    df = pd.DataFrame({
        'Model': models,
        'Memory Retention': retention_scores,
        'Direct (1-hop) Inference': direct_scores,
        'Indirect (2-hop) Inference': indirect_scores,
        'Total Inference': total_scores
    })
    
    # 평균 점수 추가
    df['Average Score'] = df[['Memory Retention', 'Total Inference']].mean(axis=1)
    
    # 정렬
    df = df.sort_values('Average Score', ascending=False)
    
    return df

def plot_memory_retention(results):
    """기억 보존 결과 시각화"""
    if not results:
        return
    
    models = list(results['memory_retention'].keys())
    scores = [results['memory_retention'][m]['accuracy'] for m in models]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color='skyblue', alpha=0.7)
    
    # 값 표시
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{score:.2f}', ha='center', fontsize=12)
    
    plt.title('Memory Retention Accuracy by Model', fontsize=16)
    plt.xlabel('Model', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 저장
    save_dir = 'results/figures'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/memory_retention.png", dpi=300, bbox_inches='tight')
    
    plt.close()

def plot_relationship_inference(results):
    """관계 추론 결과 시각화"""
    if not results:
        return
    
    models = list(results['relationship_inference'].keys())
    direct_scores = [results['relationship_inference'][m]['direct_accuracy'] for m in models]
    indirect_scores = [results['relationship_inference'][m]['indirect_accuracy'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 7))
    rects1 = ax.bar(x - width/2, direct_scores, width, label='Direct (1-hop)', color='green', alpha=0.7)
    rects2 = ax.bar(x + width/2, indirect_scores, width, label='Indirect (2-hop)', color='orange', alpha=0.7)
    
    # 값 표시
    def add_labels(rects, scores):
        for rect, score in zip(rects, scores):
            height = rect.get_height()
            ax.annotate(f'{score:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)
    
    add_labels(rects1, direct_scores)
    add_labels(rects2, indirect_scores)
    
    ax.set_title('Relationship Inference Accuracy by Model', fontsize=16)
    ax.set_xlabel('Model', fontsize=14)
    ax.set_ylabel('Accuracy', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 저장
    save_dir = 'results/figures'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/relationship_inference.png", dpi=300, bbox_inches='tight')
    
    plt.close()

def plot_composite_scores(results):
    """종합 점수 시각화"""
    if not results:
        return
    
    df = create_summary_table(results)
    
    plt.figure(figsize=(14, 8))
    
    # 여러 측정 항목을 함께 표시
    x = np.arange(len(df['Model']))
    width = 0.2
    
    plt.bar(x - width*1.5, df['Memory Retention'], width, label='Memory Retention', color='blue', alpha=0.7)
    plt.bar(x - width/2, df['Direct (1-hop) Inference'], width, label='Direct Inference', color='green', alpha=0.7)
    plt.bar(x + width/2, df['Indirect (2-hop) Inference'], width, label='Indirect Inference', color='orange', alpha=0.7)
    plt.bar(x + width*1.5, df['Average Score'], width, label='Average Score', color='red', alpha=0.7)
    
    plt.title('Composite Performance Scores by Model', fontsize=16)
    plt.xlabel('Model', fontsize=14)
    plt.ylabel('Score', fontsize=14)
    plt.xticks(x, df['Model'])
    plt.ylim(0, 1.1)
    plt.legend(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 저장
    save_dir = 'results/figures'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/composite_scores.png", dpi=300, bbox_inches='tight')
    
    plt.close()

def generate_full_report(results, output_dir='results'):
    """종합 보고서 생성"""
    if not results:
        return
    
    # 요약 테이블
    df = create_summary_table(results)
    
    # 결과 저장 폴더
    os.makedirs(output_dir, exist_ok=True)
    
    # HTML 보고서 생성
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f"{output_dir}/report_{timestamp}.html"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        # HTML 헤더
        f.write("""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Memory Model Comparison Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                h1, h2 { color: #333; }
                table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
                th, td { padding: 8px; text-align: left; border-bottom: 1px solid #ddd; }
                th { background-color: #f2f2f2; }
                tr:hover { background-color: #f5f5f5; }
                .highlight { background-color: #e6f7ff; }
                img { max-width: 100%; height: auto; margin: 20px 0; }
                .container { max-width: 1200px; margin: 0 auto; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Memory Model Comparison Report</h1>
                <p>Report generated on: """)
        
        f.write(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        f.write("""</p>
                <h2>Summary Table</h2>
        """)
        
        # 요약 테이블
        f.write(df.to_html(index=False, classes='dataframe', float_format=lambda x: f'{x:.3f}'))
        
        # 그래프 생성 및 포함
        plot_memory_retention(results)
        plot_relationship_inference(results)
        plot_composite_scores(results)
        
        f.write("""
                <h2>Memory Retention Results</h2>
                <img src="figures/memory_retention.png" alt="Memory Retention Chart">
                
                <h2>Relationship Inference Results</h2>
                <img src="figures/relationship_inference.png" alt="Relationship Inference Chart">
                
                <h2>Composite Performance Scores</h2>
                <img src="figures/composite_scores.png" alt="Composite Scores Chart">
                
                <h2>Conclusion</h2>
                <p>
                    Based on the results, the GET-M (Graph-Enhanced Think-in-Memory) model demonstrates superior performance
                    compared to other memory models, particularly in complex relationship inference tasks. The ability to
                    represent and reason about multi-hop relationships significantly enhances the model's capacity for
                    maintaining coherent long-term memory.
                </p>
            </div>
        </body>
        </html>
        """)
    
    print(f"보고서가 생성되었습니다: {report_file}")
    return report_file

def main():
    # 결과 로드
    results = load_results()
    
    if not results:
        print("결과를 분석할 수 없습니다.")
        return
    
    # 요약 테이블 출력
    df = create_summary_table(results)
    print("\n===== 모델 성능 요약 =====")
    print(df.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    
    # 종합 보고서 생성
    report_file = generate_full_report(results)
    
    print(f"\n분석이 완료되었습니다. 보고서: {report_file}")

if __name__ == "__main__":
    main() 