"""
Top-K patch选择器
"""

import torch
import torch.nn.functional as F
from typing import Dict


class TopKSelector:
    def __init__(self, K: int = 8, tau: float = 0.07):
        """
        Args:
            K: 选择的patch数量
            tau: 相似度温度
        """
        self.K = K
        self.tau = tau
    
    def select(
        self,
        Z: torch.Tensor,
        f_i: torch.Tensor,
        patch_ids: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        选择Top-K相似度最高的patch（保持原序）
        
        Args:
            Z: [B, num_queries, D] Q-Former输出
            f_i: [B, N_patches, D] patch特征
            patch_ids: [B, N_patches] patch索引
        
        Returns:
            {
                'topk_indices': [B, K],        # Top-K在原序列中的索引（已排序）
                'topk_patch_ids': [B, K],      # 对应的patch_id
                'topk_features': [B, K, D],    # Top-K patch特征
                'similarity_scores': [B, N_patches]  # 所有patch的相似度分数
            }
        """
        B, N_patches, D = f_i.shape
        
        # 查询平均池化
        z_pooled = Z.mean(dim=1, keepdim=True)  # [B, 1, D]
        
        # L2归一化
        z_norm = F.normalize(z_pooled, dim=-1)
        f_norm = F.normalize(f_i, dim=-1)
        
        # 相似度计算（带温度）
        sim = (z_norm @ f_norm.transpose(1, 2)).squeeze(1) / self.tau  # [B, N_patches]
        
        # Top-K选择
        topk_scores, topk_idx_unsorted = torch.topk(sim, self.K, dim=1)  # [B, K]
        
        # 保持原序：对索引排序
        topk_idx_sorted, _ = torch.sort(topk_idx_unsorted, dim=1)  # [B, K]
        
        # 提取对应的patch_id和特征
        topk_patch_ids = torch.gather(patch_ids, 1, topk_idx_sorted)
        topk_features = torch.gather(
            f_i,
            1,
            topk_idx_sorted.unsqueeze(-1).expand(-1, -1, D)
        )
        
        return {
            'topk_indices': topk_idx_sorted,
            'topk_patch_ids': topk_patch_ids,
            'topk_features': topk_features,
            'similarity_scores': sim
        }