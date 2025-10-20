"""
日志与形状检查工具
"""

import torch
from typing import Optional


def log_tensor_shape(
    name: str,
    tensor: torch.Tensor,
    expected_shape: Optional[str] = None,
    verbose: bool = True
):
    """
    打印张量形状并校验
    
    Args:
        name: 张量名称
        tensor: 待检查张量
        expected_shape: 期望形状字符串（如"[B,L,H,Q,I]"）
        verbose: 是否打印
    """
    actual = list(tensor.shape)
    if verbose:
        print(f"[形状] {name}: {actual}")
    
    if expected_shape:
        # 简单校验维度数
        expected_ndim = expected_shape.count(',') + 1
        assert len(actual) == expected_ndim, \
            f"{name} 维度不匹配: 期望{expected_ndim}维，实际{len(actual)}维"


def log_stats(name: str, tensor: torch.Tensor, verbose: bool = True):
    """打印张量统计信息"""
    if verbose:
        print(f"[统计] {name}: mean={tensor.mean():.6f}, "
              f"std={tensor.std():.6f}, min={tensor.min():.6f}, max={tensor.max():.6f}")