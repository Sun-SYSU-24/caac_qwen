"""
冻结图像编码器（BLIP-2 规范）
使用 CLIP ViT-L/14 提取 patch 特征与全局特征
- 显式将视觉模型放到构造时给定的 device
- 统一使用 float32，避免与下游 Q-Former 的 dtype 不一致
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor


class FrozenViTExtractor:
    def __init__(self, image_encoder: str = "openai/clip-vit-large-patch14", device: Optional[torch.device] = None):
        """
        Args:
            image_encoder: transformers 的 CLIPVisionModel 名称
            device: 放置视觉模型的设备（与训练主设备一致）
        """
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        print(f"[Image] 加载冻结图像编码器: {image_encoder}")
        # 统一采用 float32，减少 dtype 兼容问题
        self.vision = CLIPVisionModel.from_pretrained(
            image_encoder,
            torch_dtype=torch.float32
        ).to(self.device)  # 明确放到同一设备

        self.processor = CLIPImageProcessor.from_pretrained(image_encoder)

        self.vision.eval()
        for p in self.vision.parameters():
            p.requires_grad = False

        # 记录输出维度
        self.hidden_dim = self.vision.config.hidden_size  # ViT-L/14: 1024
        print(f"[Image] 冻结完成，hidden_dim={self.hidden_dim}, device={self.device}, dtype={next(self.vision.parameters()).dtype}")

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        输入: pixel_values [B, 3, H, W]（建议使用 self.processor 生成）
        返回:
            f_I: [B, D]       # [CLS] 全局特征
            f_i: [B, N, D]    # patch 序列（含 [CLS] 在首位）
            patch_ids: [B, N] # 行优先编号（保持与 f_i 对齐）
        """
        # 确保与视觉模型在同一设备
        images = images.to(self.device)

        outputs = self.vision(pixel_values=images)  # dtype 由模型决定（float32）
        last_hidden = outputs.last_hidden_state     # [B, 1+Np, D], 首位为 [CLS]
        f_I = last_hidden[:, 0]                     # [B, D]
        f_i = last_hidden                           # [B, N, D]

        B, N, _ = f_i.shape
        patch_ids = torch.arange(N, device=f_i.device).unsqueeze(0).expand(B, -1)
        return {"f_I": f_I, "f_i": f_i, "patch_ids": patch_ids}
