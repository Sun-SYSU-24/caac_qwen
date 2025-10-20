# -*- coding: utf-8 -*-
"""
AAR/CDAR 推理
- Top-K 来自 Q-Former + 冻结 ViT（保持原 patch 顺序）
- Pass-1: 统计 post-softmax 注意力 V（全量图像）
- 触发：基于 V（Top-K 均值 < 全体均值）
- Pass-2: 仅在“查询→图像”子块的 Top-K 列执行：
    * AAR：pre-softmax 列缩放（CAAC：λ_t 随 p_t 自适应）
    * CDAR：内容驱动 logits 与原始 logits 线性融合（仅跨模态子块）
- 统一切片：序列为 [image] + [text] + [generated]，Q_start=I_len，子块 = [..., Q_start:, :I_len]
- 无 temperature 警告（do_sample=False 时移除 sampling 相关参数）
"""

import os, sys, math, yaml, argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.coco import get_coco_val_loader
from models.vit_extractor import FrozenViTExtractor
from models.qformer import QFormer

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

def strip_temperature(gen_kwargs: dict, do_sample: bool):
    if not do_sample:
        for k in ("temperature", "top_p", "top_k"):
            if k in gen_kwargs:
                gen_kwargs.pop(k)

IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(3,1,1)

def tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    if img_tensor.ndim == 4:
        img_tensor = img_tensor[0]
    x = img_tensor.detach().cpu()
    if x.min() < 0 or x.max() <= 2.0:
        x = (x * IMAGENET_STD + IMAGENET_MEAN).clamp(0,1)
    x = (x * 255).clamp(0,255).byte()
    return Image.fromarray(x.permute(1,2,0).numpy())

# =============== Q-Former Top-K 选择（保持原 patch 顺序） ===============
@torch.no_grad()
def qformer_topk_indices(
    qformer: QFormer,
    vit: FrozenViTExtractor,
    processor_clip,                       # CLIPImageProcessor
    image_tensor: torch.Tensor,           
    K: int,
    tau: float = 0.07,
    device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    """
    用冻结 ViT 提取 patch 特征 f_i，用 Q-Former 查询表示与 f_i 做相似度，选 Top-K（按索引升序返回）。
    注意：这里只返回“局部 patch 索引”，不做任何映射；在 AAR/CDAR 中直接视为 [:I_len] 的列号使用。
    """
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]
    pil = tensor_to_pil(image_tensor)
    px = processor_clip(images=pil, return_tensors="pt")["pixel_values"].to(device)
    feats = vit.extract_features(px)  # dict: {"f_I": [B, D], "f_i": [B, N, D_img]}
    f_i = feats["f_i"]  # [1, N, D_img]
    N = f_i.size(1)

    tok = qformer.tokenizer(["[DEC] ."], padding="longest", return_tensors="pt").to(device)
    pad_q = torch.zeros(1, qformer.num_queries, dtype=torch.bool, device=device)
    pad_t = tok["attention_mask"] == 0
    key_pad = torch.cat([pad_q, pad_t], dim=1)
    q_init = qformer._init_states(1, device)
    t_init = qformer._embed_text(tok["input_ids"])
    hq, _ = qformer._run_transformer(q_init, t_init, "itc", key_pad, f_i)  # [1,Q,D]

    proj = None
    if hasattr(qformer, "img_proj"): proj = qformer.img_proj
    elif hasattr(qformer, "vision_proj"): proj = qformer.vision_proj
    elif hasattr(qformer, "blocks") and hasattr(qformer.blocks[0], "proj_kv"): proj = qformer.blocks[0].proj_kv
    if proj is not None:
        with torch.no_grad():
            kv = proj(f_i)  # [1,N,D]
    else:
        with torch.no_grad():
            in_dim = f_i.size(-1)
            out_dim = hq.size(-1)
            W = torch.zeros(in_dim, out_dim, device=f_i.device, dtype=f_i.dtype)
            nn = min(in_dim, out_dim)
            W[:nn, :nn] = torch.eye(nn, device=f_i.device, dtype=f_i.dtype)
            kv = torch.einsum("bnd,dh->bnh", f_i, W)  # [1,N,D]

    qv = F.normalize(hq.mean(dim=1), dim=-1)          # [1,D]
    kv = F.normalize(kv, dim=-1)                      # [1,N,D]
    sim = torch.einsum("bd,bnd->bn", qv, kv) / max(tau, 1e-6)  # [1,N]
    k = min(K, N)
    topk = torch.topk(sim[0], k=k, dim=0).indices.sort().values  # 顺序化
    return topk.detach()  # [K]

# ===================== SDPA：通用工具（GQA/掩码/布局） =====================
def _as_BHQD(x: torch.Tensor):
    """
    将 q/k/v 统一成 [B,H,L,D]，并返回 restore() 以恢复原布局。
    支持 [B,H,L,D] 或 [B,L,H,D] 两种 4D 布局；其他布局返回 (None,None,None) 交给上层决定。
    """
    if x.ndim != 4:
        return None, None, None
    B, A, L, D = x.shape
    if A <= 64 and L >= 16:
        def restore(y): return y
        return x, "BHQD", restore
    else:
        def restore(y): return y.permute(0, 2, 1, 3).contiguous()
        return x.permute(0, 2, 1, 3).contiguous(), "BLHD", restore

def _build_causal_mask(Q: int, K: int, device, dtype):
    m = torch.zeros(Q, K, dtype=dtype, device=device)
    m = m.masked_fill(torch.ones(Q, K, dtype=torch.bool, device=device).triu(1), float("-inf"))
    return m  # [Q,K] additive

def _to_additive_mask(attn_mask, target_shape, device, dtype):
    """
    将 bool/additive 掩码统一为 additive，并 reshape 成可广播到 target_shape 的形状。
    """
    if attn_mask is None:
        return None
    m = attn_mask.to(device)
    if m.dtype == torch.bool:
        add = torch.zeros_like(m, dtype=dtype).masked_fill_(m, float("-inf"))
    else:
        add = m.to(dtype)
    ts = [1] * (len(target_shape) - add.ndim) + list(add.shape)
    add = add.reshape(ts)
    return add

# =============== SDPA Hook：统计与干预（严格子块） ===============
@dataclass
class SDPARecord:
    attn: torch.Tensor  # [B,H,Q,K] 的 post-softmax 注意概率（记录用）

def _align_heads_for_sdpa(q, k, v):
    """
    对齐注意力的头数（支持双向 GQA）：若 Hq!=Hk，把头数对齐到 L=lcm(Hq,Hk)。
    返回 qL,kL,vL,fold_fn（fold_fn会把 [B,L,Q,D] 折回 [B,Hq,Q,D]）
    """
    B, Hq, Q, D = q.shape
    Hk = k.shape[1]
    assert v.shape[1] == Hk

    if Hq == Hk:
        return q, k, v, (lambda out: out)

    import math
    L = math.lcm(Hq, Hk)
    rq = L // Hq
    rk = L // Hk

    qL = q.repeat_interleave(rq, dim=1)  # [B, L, Q, D]
    kL = k.repeat_interleave(rk, dim=1)  # [B, L, K, D]
    vL = v.repeat_interleave(rk, dim=1)  # [B, L, K, D]

    def fold_fn(outL):
        return outL.view(B, Hq, rq, Q, D).mean(dim=2)

    return qL, kL, vL, fold_fn

# -------- StatsHook（观察，不改变前向） --------
class StatsHook:
    """Pass-1: 只统计,不改变前向输出"""
    def __init__(self, max_calls=1024):
        import torch.nn.functional as Fnn
        self._orig = Fnn.scaled_dot_product_attention
        self.calls: List[SDPARecord] = []
        self.max_calls = max_calls

    def __enter__(self):
        import torch.nn.functional as Fnn
        calls = self.calls
        max_calls = self.max_calls
        orig = self._orig

        def _patched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            out = orig(q, k, v, attn_mask=attn_mask,
                       dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
            try:
                q4, _, _ = _as_BHQD(q)
                k4, _, _ = _as_BHQD(k)
                v4, _, _ = _as_BHQD(v)
                if q4 is not None and k4 is not None and v4 is not None and len(calls) < max_calls:
                    qL, kL, _, _ = _align_heads_for_sdpa(q4, k4, v4)
                    B, L, Q, D = qL.shape
                    Klen = kL.shape[-2]
                    s = (1.0 / math.sqrt(D)) if (scale is None) else scale
                    logits = torch.matmul(qL.float(), kL.float().transpose(-2, -1)) * s
                    if attn_mask is not None:
                        add = attn_mask
                        if add.dtype == torch.bool:
                            add = add.masked_fill(add, float("-inf")).to(logits.dtype)
                        while add.dim() < 4:
                            add = add.unsqueeze(0)
                        logits = logits + add
                    if is_causal:
                        cm = torch.triu(torch.ones(Q, Klen, device=logits.device, dtype=torch.bool), 1)
                        logits = logits.masked_fill(cm, float('-inf'))
                    probs = torch.softmax(logits, dim=-1).detach().to('cpu')
                    calls.append(SDPARecord(attn=probs))
            except Exception:
                pass
            return out

        self._patched = _patched
        Fnn.scaled_dot_product_attention = _patched
        return self

    def __exit__(self, et, ev, tb):
        import torch.nn.functional as Fnn
        Fnn.scaled_dot_product_attention = self._orig

# -------- InterveneHook（AAR + 可选 CDAR：手写 SDPA，安全处理 GQA/Mask） --------
class InterveneHook:
    """
    Pass-2: 只在“查询→图像”子块（[..., Q_start:, :I_len]）对 Top-K 列做 AAR 列偏置；
            若 gamma>0 则额外启用 CDAR 内容融合（仅 [:, :, Q_start:, :I_len]）。
    优先选择“手写 SDPA”路径(稳定控制 logits), 若遇到非常规布局则回退官方实现。
    """
    def __init__(self, I_len: int, Q_start: int,
                 topk_idx: torch.Tensor,  # [K]
                 log_lambda: float,
                 gamma: float,
                 layers: Optional[List[int]] = None,
                 layer_counter: Optional[List[int]] = None):
        import torch.nn.functional as Fnn
        self._orig = Fnn.scaled_dot_product_attention
        self.I_len = int(I_len)
        self.Q_start = int(Q_start)
        self.cols = topk_idx
        self.log_lambda = float(log_lambda)
        self.gamma = float(gamma)          # CDAR 系数，可为 0
        self.layers = set(layers or [])
        self.layer_counter = layer_counter

    def __enter__(self):
        import torch.nn.functional as Fnn
        I_len = self.I_len
        Qs = self.Q_start
        cols = self.cols
        loglam = self.log_lambda
        gamma = self.gamma
        layers = self.layers
        counter = self.layer_counter
        orig = self._orig

        def _patched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            # 当前“层号”（近似）
            cur_layer = counter[0] if counter is not None else 0
            if counter is not None:
                counter[0] += 1

            # 统一为 [B,H,L,D]；不兼容则直接回退
            q4, _, restore_q = _as_BHQD(q)
            k4, _, _ = _as_BHQD(k)
            v4, _, _ = _as_BHQD(v)
            if q4 is None or k4 is None or v4 is None:
                return orig(q, k, v, attn_mask=attn_mask,
                            dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)

            B, Hq, Q, D = q4.shape
            Klen = k4.shape[-2]
            s = (1.0 / math.sqrt(D)) if (scale is None) else scale

            # 如无需干预（既无 AAR 列偏置也无 CDAR 内容融合），走原生
            need_any = (I_len > 0 and Qs < Q and (len(layers) == 0 or cur_layer in layers))
            use_cols = None
            if need_any and cols is not None and cols.numel() > 0:
                use_cols = torch.unique(cols[(cols >= 0) & (cols < I_len)])
                if use_cols.numel() == 0:
                    use_cols = None
            if not need_any or (use_cols is None and gamma <= 0.0 and loglam == 0.0):
                return orig(q, k, v, attn_mask=attn_mask,
                            dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)

            # -------- 手写 SDPA：对齐头（GQA） -> 构造 logits -> 干预 -> softmax -> 乘 V --------
            qL, kL, vL, fold_fn = _align_heads_for_sdpa(q4, k4, v4)  # qL:[B,L,Q,D], kL:[B,L,K,D]
            # logits 计算用 float32 稳定 softmax
            qLf = qL.to(torch.float32)
            kLf = kL.to(torch.float32)

            scores = torch.matmul(qLf, kLf.transpose(-2, -1)) * float(s)   # [B,L,Q,K]

            # 合并外部/因果 mask 为 additive，并加到 scores
            add = None
            if attn_mask is not None:
                add = attn_mask
                if add.dtype == torch.bool:
                    add = add.masked_fill(add, float("-inf")).to(scores.dtype)
                while add.dim() < 4:
                    add = add.unsqueeze(0)
                scores = scores + add
            if is_causal:
                cm = torch.triu(torch.ones(Q, Klen, device=scores.device, dtype=torch.bool), 1)
                scores = scores.masked_fill(cm, float("-inf"))

            # AAR：对“查询→图像”片段的 Top-K 列添加列偏置
            if use_cols is not None and loglam != 0.0:
                bias = torch.zeros(Klen, dtype=scores.dtype, device=scores.device)
                bias[use_cols.to(scores.device)] = loglam
                scores[:, :, Qs:, :] = scores[:, :, Qs:, :] + bias.view(1, 1, 1, Klen)

            # CDAR：内容融合（仅 [:, :, Q_start:, :I_len]）
            if gamma > 0.0 and I_len > 0:
                qn = F.normalize(qLf, dim=-1)
                kn = F.normalize(kLf, dim=-1)
                content = torch.matmul(qn, kn.transpose(-2, -1)) * float(s)
                scores[:, :, Qs:, :I_len] = (
                    (1.0 - gamma) * scores[:, :, Qs:, :I_len] +
                    gamma * content[:, :, Qs:, :I_len]
                )

            probs = torch.softmax(scores, dim=-1)                      # [B,L,Q,K] float32
            outL  = torch.matmul(probs, vL.to(probs.dtype))            # [B,L,Q,D]
            out   = fold_fn(outL).to(q.dtype)                          # [B,Hq,Q,D] -> 原 dtype
            return restore_q(out)

        self._patched = _patched
        Fnn.scaled_dot_product_attention = _patched
        return self

    def __exit__(self, et, ev, tb):
        import torch.nn.functional as Fnn
        Fnn.scaled_dot_product_attention = self._orig

# =============== AAR 触发（仅基于 V） ===============
def compute_trigger_from_V(attn_list: List[SDPARecord], I_len: int, Q_start: int, topk_idx: torch.Tensor) -> bool:
    """
    计算 mean_topk 与 mean_all(只在“查询→图像”子块), 若 mean_topk < mean_all 则触发。
    """
    if not attn_list or I_len <= 0:
        return False

    V = attn_list[-1].attn  # [B,H,Q,K] on CPU
    if V.ndim != 4 or V.size(-1) < I_len:
        return False

    cross = V[..., Q_start:, :I_len]  # [B,H,Q_text, I_len] on CPU
    if cross.numel() == 0:
        return False

    if topk_idx is None or topk_idx.numel() == 0:
        return False
    cols = topk_idx.to(dtype=torch.long, device=cross.device)
    cols = cols[(cols >= 0) & (cols < I_len)]
    if cols.numel() == 0:
        return False

    mean_all = cross.mean().item()
    mean_topk = cross.index_select(dim=-1, index=cols).mean().item()
    return (mean_topk <= mean_all)

# =============== 主流程 ===============
def _decode_new_tokens(processor, seq_tensor: torch.Tensor, in_len: int) -> str:
    """只解码新生成的 token 段"""
    if seq_tensor.dim() == 1:
        seq_tensor = seq_tensor.unsqueeze(0)
    gen_ids = seq_tensor[:, in_len:]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    for tag in ("system\nYou are a helpful assistant.\n", "user\n", "assistant\n"):
        if tag in text:
            text = text.split(tag)[-1].strip()
    return text

def run_infer(config_path: str, max_new_tokens: Optional[int] = None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # 生成参数（去除 temperature 警告）
    gen = cfg.get("generation", {})
    if max_new_tokens is not None:
        gen["max_new_tokens"] = int(max_new_tokens)
    do_sample = bool(gen.get("do_sample", False))
    gen_kwargs = {
        "max_new_tokens": int(gen.get("max_new_tokens", 512)),
        "do_sample": do_sample,
        "use_cache": True,
        "return_dict_in_generate": True,
    }
    if do_sample:
        if "top_p" in gen: gen_kwargs["top_p"] = float(gen.get("top_p", 1.0))
        if "temperature" in gen: gen_kwargs["temperature"] = float(gen.get("temperature", 1.0))
        if "top_k" in gen: gen_kwargs["top_k"] = int(gen.get("top_k", 50))
    strip_temperature(gen_kwargs, do_sample)

    # AAR / CDAR 超参（default.yaml）
    aar = cfg.get("aar", {"enabled": True, "top_k": 8, "lambda_min": 1.0, "lambda_max": 1.5, "layers": list(range(10))})
    cdar = cfg.get("cdar", {"enabled": True, "gamma": 0.4, "layers": list(range(10))})

    # 加载Qwen
    model_name = cfg["model"]["qwen_ckpt"]
    print(f"[Load Qwen] {model_name}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
    device = model.device

    if not do_sample:
        gc = model.generation_config
        for k in ("temperature", "top_p", "top_k", "typical_p"):
            if hasattr(gc, k):
                try:
                    setattr(gc, k, None)
                except Exception:
                    pass

    # 加载 Q-Former/ViT 以获取 Top-K
    print("[Load Q-Former/ViT] for Top-K selection")
    qf_cfg = cfg["qformer"]
    qformer = QFormer(
        num_queries=qf_cfg["num_queries"], hidden_dim=qf_cfg["hidden_dim"],
        num_heads=qf_cfg["num_heads"], num_layers=qf_cfg["num_layers"],
        cross_every_n=qf_cfg["cross_every_n"], tau_c=float(qf_cfg.get("tau_c",0.2)),
        vocab=qf_cfg["vocab"], max_txt_len=qf_cfg["max_txt_len"],
        add_dec_token=qf_cfg["add_dec_token"], init_from_bert=False,
        image_hidden_dim=cfg["model"]["image_hidden_dim"]
    ).to(device)
    qformer.eval()

    # 加载训练好的 ckpt
    q_ckpt = torch.load(cfg["qformer_ckpt"], map_location="cpu")
    qformer.load_state_dict(q_ckpt["qformer_state_dict"], strict=False)

    from transformers import CLIPImageProcessor
    vit = FrozenViTExtractor(cfg["model"]["image_encoder"], device=device)
    clip_proc = CLIPImageProcessor.from_pretrained(cfg["model"]["image_encoder"])

    # Data
    prompt = gen.get("prompt", "Please describe this image in detail.")
    val_loader = get_coco_val_loader(cfg, sample=True)
    out = []

    # 层计数器（InterveneHook 用来识别层号）
    layer_counter = [0]

    pbar = tqdm(val_loader, total=len(val_loader), desc="[Infer AAR/CDAR]")
    for batch in pbar:
        pil = tensor_to_pil(batch["image"])
        image_id = int(batch["image_id"])

        messages = [
            {"role": "user", "content": [{"type":"image","image":pil}, {"type":"text","text":prompt}]}
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # multimodal 编码
        proc_inputs = processor(images=pil, text=chat_text, return_tensors="pt").to(device)
        text_only_ids = processor.tokenizer(chat_text, return_tensors="pt").input_ids.to(device)
        text_len = text_only_ids.shape[1]

        # ---- Q-Former计算Top-K ----
        K_req = int(aar.get("top_k", 8))
        topk_idx = qformer_topk_indices(qformer, vit, clip_proc, batch["image"].to(device), K_req, device=device)

        # ================= Pass-1：统计 V =================
        model.config.use_cache = False
        with StatsHook() as stats:
            _ = model.generate(
                input_ids=proc_inputs["input_ids"],
                attention_mask=proc_inputs.get("attention_mask", None),
                pixel_values=proc_inputs.get("pixel_values", None),
                image_grid_thw=proc_inputs.get("image_grid_thw", None),
                max_new_tokens=1,
                do_sample=False,
                use_cache=False,
                return_dict_in_generate=True,
            )

        V_last = stats.calls[-1].attn if stats.calls else None    # [B,H,Q,K]
        if V_last is None:
            output = model.generate(
                input_ids=proc_inputs["input_ids"],
                attention_mask=proc_inputs.get("attention_mask", None),
                pixel_values=proc_inputs.get("pixel_values", None),
                image_grid_thw=proc_inputs.get("image_grid_thw", None),
                **gen_kwargs
            )
            seq = output.sequences if hasattr(output, "sequences") else output
            start = proc_inputs["input_ids"].shape[1]
            text = _decode_new_tokens(processor, seq, start)
            out.append({"image_id": image_id, "caption": text, "aar_used": False, "cdar_used": False})
            continue

        K_all = V_last.shape[-1]
        I_len = int(max(K_all - text_len, 0))
        Q_start = I_len

        # 只保留 [:I_len) 的 Top-K
        cols = topk_idx[(topk_idx >= 0) & (topk_idx < I_len)] if topk_idx.numel() > 0 else topk_idx
        cols = torch.unique(cols)

        # 触发判定（基于 V）
        triggered = bool(aar.get("enabled", True)) and compute_trigger_from_V(stats.calls, I_len, Q_start, cols)

        # 动态 λ_t（CAAC）-> 拉高top-k图像列注意力
        lam_min = float(aar.get("lambda_min", 1.0))
        lam_max = float(aar.get("lambda_max", 1.5))
        p_t = 0.5
        if stats.calls:
            cross = V_last[..., Q_start:, :I_len]
            if cross.numel() > 0:
                p_t = float(cross.max().item())
        lam_t = lam_min * p_t + lam_max * (1.0 - p_t)
        log_lambda = math.log(max(lam_t, 1e-6))

        # ================= Pass-2：干预生成 =================
        model.config.use_cache = True
        layer_counter[0] = 0
        layers = list(aar.get("layers", list(range(10))))
        cdar_layers = list(cdar.get("layers", list(range(10))))
        gamma = float(cdar.get("gamma", 0.0)) if cdar.get("enabled", True) else 0.0

        with InterveneHook(
            I_len=I_len,
            Q_start=Q_start,
            topk_idx=cols.to(device),
            log_lambda=(log_lambda if (triggered and aar.get("enabled", True) and cols.numel()>0) else 0.0),
            gamma=gamma,
            layers=sorted(set(layers) | set(cdar_layers)),
            layer_counter=layer_counter
        ):
            output = model.generate(
                input_ids=proc_inputs["input_ids"],
                attention_mask=proc_inputs.get("attention_mask", None),
                pixel_values=proc_inputs.get("pixel_values", None),
                image_grid_thw=proc_inputs.get("image_grid_thw", None),
                **gen_kwargs
            )

        seq = output.sequences if hasattr(output, "sequences") else output
        start = proc_inputs["input_ids"].shape[1]
        text = _decode_new_tokens(processor, seq, start)

        out.append({
            "image_id": image_id,
            "caption": text,
            "I_len": I_len,
            "Q_start": Q_start,
            "K_used": int(cols.numel()),
            "AAR_trigger": bool(triggered and cols.numel()>0),
            "lambda_t": round(lam_t, 4),
            "CDAR_gamma": gamma,
        })

        pbar.set_postfix({
            "I_len": I_len,
            "AAR": "On" if (triggered and cols.numel()>0 and aar.get("enabled", True)) else "Off",
            "CDAR": "On" if (gamma > 0) else "Off",
            "K": int(cols.numel())
        })

    # 保存
    save_path = cfg.get("output", {}).get("caption_file", "captions_output_arr_cdar.json")
    import json
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[Save] captions -> {save_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    args = ap.parse_args()
    run_infer(args.config, args.max_new_tokens)
