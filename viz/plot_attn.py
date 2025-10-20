"""
V vs V_u per-layer曲线
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import argparse


def plot_v_vu_comparison(output_dir: str = 'viz_out'):
    """
    绘制V vs V_u对比曲线
    
    Args:
        output_dir: 包含.npy文件的目录
    """
    # 加载数据
    v_mean_path = os.path.join(output_dir, 'V_mean_per_layer.npy')
    vu_mean_path = os.path.join(output_dir, 'V_u_mean_per_layer.npy')
    
    if not os.path.exists(v_mean_path):
        print(f"[错误] 未找到: {v_mean_path}")
        return
    
    V_mean = np.load(v_mean_path)
    
    plt.figure(figsize=(10, 6))
    plt.plot(V_mean, label='V (全量)', marker='o', linewidth=2)
    
    if os.path.exists(vu_mean_path):
        V_u_mean = np.load(vu_mean_path)
        plt.plot(V_u_mean, label='V_u (Top-K)', marker='s', linewidth=2)
    
    plt.xlabel('Layer Index', fontsize=12)
    plt.ylabel('Mean Attention Weight', fontsize=12)
    plt.title('V vs V_u: Per-Layer Mean Attention', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    output_path = os.path.join(output_dir, 'v_vs_vu.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[可视化] 保存到: {output_path}")
    
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='viz_out')
    
    args = parser.parse_args()
    plot_v_vu_comparison(args.dir)