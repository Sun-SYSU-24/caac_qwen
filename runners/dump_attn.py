"""
导出V/V_u与可视化数据
"""

import os
import sys
import argparse
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def dump_attn_analysis(attn_stats_path: str, output_dir: str = 'viz_out'):
    """
    分析并导出注意力统计
    
    Args:
        attn_stats_path: attn_stats.pth路径
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"[分析] 加载注意力统计: {attn_stats_path}")
    data = torch.load(attn_stats_path, map_location='cpu')
    
    V = data.get('V')              # [N, B, L, H, Q, I]
    V_u = data.get('V_u')          # [N, B, L, H, Q, K]
    trigger_mask = data.get('trigger_mask')  # [N, L, H]
    
    if V is None:
        print("[警告] V数据为空")
        return
    
    print(f"[分析] V shape: {V.shape}")
    if V_u is not None:
        print(f"[分析] V_u shape: {V_u.shape}")
    if trigger_mask is not None:
        print(f"[分析] trigger_mask shape: {trigger_mask.shape}")
    
    # 计算per-layer均值
    V_mean_per_layer = V.mean(dim=(0, 1, 2, 3, 4)).numpy()  # [L]
    if V_u is not None:
        V_u_mean_per_layer = V_u.mean(dim=(0, 1, 2, 3, 4)).numpy()  # [L]
    else:
        V_u_mean_per_layer = None
    
    # 导出曲线数据
    np.save(os.path.join(output_dir, 'V_mean_per_layer.npy'), V_mean_per_layer)
    if V_u_mean_per_layer is not None:
        np.save(os.path.join(output_dir, 'V_u_mean_per_layer.npy'), V_u_mean_per_layer)
    
    print(f"[保存] V均值曲线: {output_dir}/V_mean_per_layer.npy")
    
    # trigger_mask统计
    if trigger_mask is not None:
        trigger_rate = trigger_mask.float().mean().item()
        print(f"\n[统计] AAR全局触发率: {trigger_rate:.2%}")
        
        # 按层统计
        trigger_per_layer = trigger_mask.float().mean(dim=(0, 2)).numpy()  # [L]
        print("\n[统计] AAR按层触发率:")
        for l, rate in enumerate(trigger_per_layer):
            print(f"  Layer {l}: {rate:.2%}")
        
        np.save(os.path.join(output_dir, 'trigger_per_layer.npy'), trigger_per_layer)
    
    print(f"\n[分析] 完成！输出目录: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--attn_stats', type=str, default='attn_stats.pth')
    parser.add_argument('--output_dir', type=str, default='viz_out')
    
    args = parser.parse_args()
    dump_attn_analysis(args.attn_stats, args.output_dir)