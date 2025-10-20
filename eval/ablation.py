"""
消融实验网格：K、γ、AAR/CDAR开关
"""

import os
import sys
import copy
import yaml
import pandas as pd
from itertools import product

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runners.infer_caption import infer_with_mitigation
from eval.deepseek_score import evaluate_with_deepseek


def run_ablation_grid(config_path: str):
    """
    运行消融实验网格
    """
    with open(config_path) as f:
        base_config = yaml.safe_load(f)
    
    # 定义网格
    K_values = [4, 8, 16]
    gamma_values = [0.2, 0.4, 0.6]
    aar_states = [True, False]
    cdar_states = [True, False]
    
    results = []
    
    for K, gamma, aar_on, cdar_on in product(K_values, gamma_values, aar_states, cdar_states):
        print(f"\n[消融] K={K}, γ={gamma}, AAR={aar_on}, CDAR={cdar_on}")
        
        # 修改配置
        cfg = copy.deepcopy(base_config)
        cfg['qformer']['top_k'] = K
        cfg['cdar']['gamma'] = gamma
        cfg['aar']['enabled'] = aar_on
        cfg['cdar']['enabled'] = cdar_on
        
        # 保存临时配置
        temp_config_path = 'temp_ablation_config.yaml'
        with open(temp_config_path, 'w') as f:
            yaml.dump(cfg, f)
        
        try:
            # 运行推理
            infer_with_mitigation(temp_config_path)
            
            # 评测（需要基准captions）
            # scores = evaluate_with_deepseek(...)
            
            results.append({
                'K': K,
                'gamma': gamma,
                'aar': aar_on,
                'cdar': cdar_on,
                # 'C_mean': scores['C']['A_mean'],
                # 'D_mean': scores['D']['A_mean']
            })
        except Exception as e:
            print(f"[错误] 实验失败: {e}")
        
        os.remove(temp_config_path)
    
    # 输出表格
    df = pd.DataFrame(results)
    df.to_csv('ablation_results.csv', index=False)
    print("\n[消融] 结果保存: ablation_results.csv")
    print(df)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    
    run_ablation_grid(args.config)