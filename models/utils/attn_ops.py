"""
注意力操作工具：切片、trigger_mask计算、位置归一化
"""

import torch
from typing import Optional


def extract_query_to_image(
    attn_weights: torch.Tensor,
    n_image: int,
    n_text_gen: int = 0
) -> torch.Tensor:
    """
    从完整注意力矩阵提取"查询→图像"片段
    
    规则：图像tokens在序列最前
    - I_len = n_image
    - Q_start = I_len（查询起始 = 图像token结束）
    
    Args:
        attn_weights: [B, L, H, Seq, Seq] 或 [B, H, Seq, Seq]
        n_image: 图像token数量
        n_text_gen: 文本+已生成token数量（查询长度）
    
    Returns:
        [B, L, H, Q, I] 或 [B, H, Q, I]
    """
    I_len = n_image
    Q_start = I_len
    
    if attn_weights.ndim == 5:
        # 批量多层: [B, L, H, Seq, Seq]
        return attn_weights[:, :, :, Q_start:, :I_len]
    elif attn_weights.ndim == 4:
        # 单层: [B, H, Seq, Seq]
        return attn_weights[:, :, Q_start:, :I_len]
    else:
        raise ValueError(f"不支持的attn_weights维度: {attn_weights.shape}")


def compute_trigger_mask(
    V: torch.Tensor,
    topk_indices: torch.Tensor
) -> torch.Tensor:
    """
    计算AAR触发标记（只用V，不用V_u）
    
    规则：对每层每头，若"Top-K patch的注意力均值" < "全部patch的注意力均值"，则触发
    
    Args:
        V: [B, L, H, Q, I] 第一次前向的"查询→图像"注意力（softmax后）
        topk_indices: [B, K] Top-K patch在I维度的索引
    
    Returns:
        trigger_mask: [L, H] bool，True表示该层该头需要触发AAR
    """
    B, L, H, Q, I = V.shape
    K = topk_indices.shape[1]
    
    mask = torch.zeros(L, H, dtype=torch.bool, device=V.device)
    
    for l in range(L):
        for h in range(H):
            V_lh = V[:, l, h, :, :]  # [B, Q, I]
            
            # 计算全部图像patch的均值
            mean_all = V_lh.mean().item()
            
            # 计算Top-K对应patch的均值
            topk_attn_list = []
            for b in range(B):
                cols = topk_indices[b]  # [K]
                topk_attn_list.append(V_lh[b, :, cols].mean().item())
            mean_topk = sum(topk_attn_list) / len(topk_attn_list)
            
            # 判定：若mean_topk < mean_all，触发
            if mean_topk < mean_all:
                mask[l, h] = True
    
    return mask


def normalize_image_positions(
    position_ids: torch.Tensor,
    n_image: int,
    n_text: int
) -> torch.Tensor:
    """
    归一化图像token的position_ids（CDAR用）
    
    规则：将图像token的position_ids统一设为n_text（文本段末尾索引）
    
    Args:
        position_ids: [B, seq_len]
        n_image: 图像token数量
        n_text: 文本token数量
    
    Returns:
        position_ids_norm: [B, seq_len]，图像部分统一为n_text
    """
    pos_norm = position_ids.clone()
    I_start, I_end = 0, n_image
    pos_norm[:, I_start:I_end] = n_text
    return pos_norm