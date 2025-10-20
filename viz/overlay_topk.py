"""
Top-K可视化：heatmap + boxes双模式
"""

import cv2
import numpy as np
import argparse


def visualize_topk(
    image_path: str,
    topk_indices: np.ndarray,
    similarity_scores: np.ndarray,
    patch_size: int = 14,
    mode: str = 'heatmap',
    output_path: str = 'topk_viz.png'
):
    """
    可视化Top-K patch
    
    Args:
        image_path: 原图路径
        topk_indices: [K] Top-K patch索引
        similarity_scores: [N_patches] 相似度分数
        patch_size: patch大小
        mode: 'heatmap' 或 'boxes'
        output_path: 输出路径
    """
    # 加载图像
    image = cv2.imread(image_path)
    H, W = image.shape[:2]
    
    n_patches_h = H // patch_size
    n_patches_w = W // patch_size
    
    if mode == 'heatmap':
        # 生成热力图
        heatmap = np.zeros((n_patches_h, n_patches_w), dtype=np.float32)
        
        for idx in topk_indices:
            i = idx // n_patches_w
            j = idx % n_patches_w
            if i < n_patches_h and j < n_patches_w:
                heatmap[i, j] = similarity_scores[idx]
        
        # 归一化
        if heatmap.max() > 0:
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        
        # 上采样到原图尺寸
        heatmap_full = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_LINEAR)
        heatmap_full = (heatmap_full * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_full, cv2.COLORMAP_JET)
        
        # α混合
        overlay = cv2.addWeighted(image, 0.6, heatmap_color, 0.4, 0)
    
    elif mode == 'boxes':
        # 绘制Top-K bounding boxes
        overlay = image.copy()
        for idx in topk_indices:
            i = idx // n_patches_w
            j = idx % n_patches_w
            x1, y1 = j * patch_size, i * patch_size
            x2, y2 = min(x1 + patch_size, W), min(y1 + patch_size, H)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    else:
        raise ValueError(f"不支持的模式: {mode}")
    
    # 保存
    cv2.imwrite(output_path, overlay)
    print(f"[可视化] 保存到: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--mode', type=str, default='heatmap', choices=['heatmap', 'boxes'])
    parser.add_argument('--output', type=str, default='topk_viz.png')
    
    args = parser.parse_args()
    
    # Mock数据
    topk_indices = np.array([10, 25, 40, 55, 70, 85, 100, 115])
    similarity_scores = np.random.rand(256)
    
    visualize_topk(
        args.image,
        topk_indices,
        similarity_scores,
        mode=args.mode,
        output_path=args.output
    )