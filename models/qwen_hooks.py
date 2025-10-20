"""
Qwen 注意力 Hook 管理器（Qwen2.5-VL 版）
- 统计 Hook：softmax 后收集 "查询→图像" 片段
- AAR Hook：post-softmax 近似缩放 Top-K 列，生成循环中基于 ctx.p_t 动态设置 λ_t
- CDAR Hook（lite）：post-softmax 上对 "查询→图像" 片段做 γ 融合（Top-K 均值近似内容注意）
- 兼容不同 Qwen 实现的命名差异（model/transformer/...; self_attn/attn/...）
"""

from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


def _find_decoder_layers(model: nn.Module) -> List[nn.Module]:
    # 常见容器名
    for root_name in ["model", "transformer", "language_model", "backbone", "base_model"]:
        root = getattr(model, root_name, None)
        if root is None:
            continue
        if hasattr(root, "layers") and isinstance(root.layers, (list, tuple)):
            return list(root.layers)
        if hasattr(root, "h") and isinstance(root.h, (list, tuple)):
            return list(root.h)
    if hasattr(model, "layers") and isinstance(model.layers, (list, tuple)):
        return list(model.layers)
    raise RuntimeError("未能定位 decoder layers（尝试过 model/transformer/...）。")


def _get_attn_module(layer: nn.Module) -> Optional[nn.Module]:
    for name in ["self_attn", "attn", "attention", "self_attention"]:
        m = getattr(layer, name, None)
        if isinstance(m, nn.Module):
            return m
    for name, m in layer.named_modules():
        if "attn" in name and isinstance(m, nn.Module):
            return m
    return None


class HookContext:
    def __init__(self):
        self.p_t = 1.0
        self.trigger_mask: Optional[torch.Tensor] = None  # [L,H] bool
        self.topk_indices: Optional[torch.Tensor] = None  # [B,K]
        self.n_image = 0
        self.n_text = 0

        # 配置
        self.aar_enabled = False
        self.cdar_enabled = False
        self.aar_layers: List[int] = []
        self.cdar_layers: List[int] = []
        self.lambda_min = 1.0
        self.lambda_max = 1.5
        self.gamma = 0.4

    def update_p_t(self, logits: torch.Tensor):
        probs = F.softmax(logits, dim=-1)
        self.p_t = float(probs.max().item())


class QwenHookManager:
    def __init__(self, model: nn.Module, ctx: HookContext):
        self.model = model
        self.ctx = ctx
        self.handles: List[Any] = []
        self.collected_attn: Dict[int, torch.Tensor] = {}
        self.decoder_layers = _find_decoder_layers(model)

    def register_stat_hook(self, layer_idx: int):
        layer = self.decoder_layers[layer_idx]
        attn_module = _get_attn_module(layer)
        if attn_module is None:
            print(f"[STAT] 层 {layer_idx} 未找到注意力子模块，跳过统计 hook。")
            return
        def hook_fn(module, input, output):
            # 期望 output=(attn_output, attn_weights, ...)
            if isinstance(output, tuple) and len(output) >= 2:
                attn_weights = output[1]  # [B,H,Seq,Seq] (softmax 后)
                if attn_weights is not None:
                    I_len = self.ctx.n_image
                    Q_start = I_len
                    V = attn_weights[:, :, Q_start:, :I_len]  # [B,H,Q,I]
                    self.collected_attn[layer_idx] = V
        handle = attn_module.register_forward_hook(hook_fn)
        self.handles.append(handle)

    def register_aar_hook(self, layer_idx: int):
        layer = self.decoder_layers[layer_idx]
        attn_module = _get_attn_module(layer)
        if attn_module is None:
            print(f"[AAR] 层 {layer_idx} 未找到注意力子模块，跳过 AAR hook。")
            return
        def hook_fn(module, input, output):
            if not self.ctx.aar_enabled:
                return output
            if self.ctx.trigger_mask is None or self.ctx.topk_indices is None:
                return output
            if not (isinstance(output, tuple) and len(output) >= 2):
                return output

            attn_weights = output[1]  # [B,H,Seq,Seq] (softmax 后)
            if attn_weights is None:
                return output

            B, H, Seq, _ = attn_weights.shape
            I_len = self.ctx.n_image
            Q_start = I_len
            trig = self.ctx.trigger_mask[layer_idx, :]  # [H] bool
            S = self.ctx.topk_indices  # [B,K]

            # 动态 λ_t
            p_t = self.ctx.p_t
            lambda_t = self.ctx.lambda_min * p_t + self.ctx.lambda_max * (1.0 - p_t)

            # 对 "查询→图像" Top-K 列放大，然后 L1 归一
            for h in range(H):
                if bool(trig[h]):
                    for b in range(B):
                        attn_weights[b, h, Q_start:, S[b]] *= lambda_t
                    attn_weights[:, h, Q_start:, :I_len] = F.normalize(
                        attn_weights[:, h, Q_start:, :I_len].clamp_min(1e-8), p=1, dim=-1
                    )

            return (output[0], attn_weights, *output[2:])
        handle = attn_module.register_forward_hook(hook_fn)
        self.handles.append(handle)

    def register_cdar_hook(self, layer_idx: int):
        layer = self.decoder_layers[layer_idx]
        attn_module = _get_attn_module(layer)
        if attn_module is None:
            print(f"[CDAR] 层 {layer_idx} 未找到注意力子模块，跳过 CDAR hook。")
            return
        def hook_fn(module, input, output):
            if not self.ctx.cdar_enabled:
                return output
            if self.ctx.topk_indices is None:
                return output
            if not (isinstance(output, tuple) and len(output) >= 2):
                return output

            attn_weights = output[1]  # [B,H,Seq,Seq]
            if attn_weights is None:
                return output

            B, H, Seq, _ = attn_weights.shape
            I_len = self.ctx.n_image
            Q_start = I_len
            gamma = self.ctx.gamma
            A = attn_weights[:, :, Q_start:, :I_len]  # [B,H,Q,I]
            S = self.ctx.topk_indices  # [B,K]

            # Top-K 均值近似内容注意
            A_content = torch.zeros_like(A)
            for b in range(B):
                cols = S[b].tolist()
                mu = A[b, :, :, cols].mean(dim=-1, keepdim=True)  # [H,Q,1]
                A_content[b] = mu.expand(-1, -1, I_len)

            A_ref = gamma * A_content + (1.0 - gamma) * A
            A_ref = torch.clamp(A_ref, min=1e-8)
            A_ref = A_ref / A_ref.sum(dim=-1, keepdim=True)

            attn_weights[:, :, Q_start:, :I_len] = A_ref
            return (output[0], attn_weights, *output[2:])
        handle = attn_module.register_forward_hook(hook_fn)
        self.handles.append(handle)

    def remove_all_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.collected_attn.clear()
