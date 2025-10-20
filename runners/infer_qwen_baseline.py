# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 纯原生基线推理：
- 不使用 Q-Former、AAR、CDAR 或任何注意力 hook
- 直接把图片 + 文本送入 Qwen2.5-VL
- 只解码“新生成”的 tokens，避免把 system/user/assistant 模板回显到 caption
- 采样数量、随机种子等由你现有的 get_coco_val_loader 和 default.yaml 控制
"""

import os, sys, yaml, json, argparse
from typing import Optional

import torch
from PIL import Image
from tqdm import tqdm

# 你的项目结构
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.coco import get_coco_val_loader

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

# ====== 小工具：把你 dataloader 里规范化的 Tensor 还原成 PIL，避免色彩偏差 ======
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

def tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    if img_tensor.ndim == 4:
        img_tensor = img_tensor[0]
    x = img_tensor.detach().cpu()
    # 你的数据通常是 ImageNet 规范化过的，这里反规范化
    if x.min() < 0 or x.max() <= 2.0:
        x = (x * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)
    x = (x * 255).clamp(0, 255).byte()
    return Image.fromarray(x.permute(1, 2, 0).numpy())

def decode_new_tokens(processor, seq_tensor: torch.Tensor, in_len: int) -> str:
    """只解码新生成的 token 段，避免把 system/user/assistant 模板带进 caption"""
    if seq_tensor.dim() == 1:
        seq_tensor = seq_tensor.unsqueeze(0)
    gen_ids = seq_tensor[:, in_len:]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    # 再稳妥清理一次（万一模型回显了标签）
    for tag in ("system\nYou are a helpful assistant.\n", "user\n", "assistant\n"):
        if tag in text:
            text = text.split(tag)[-1].strip()
    return text

def run_infer_baseline(config_path: str,
                       max_new_tokens: Optional[int] = None,
                       out_path: Optional[str] = None):
    # 1) 读配置
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    gen_cfg = cfg.get("generation", {})
    if max_new_tokens is not None:
        gen_cfg["max_new_tokens"] = int(max_new_tokens)

    do_sample = bool(gen_cfg.get("do_sample", False))
    gen_kwargs = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 128)),
        "do_sample": do_sample,
        "use_cache": True,
        "return_dict_in_generate": True,  # 统一拿到 sequences
    }
    # 只有采样时才使用采样参数，避免 Warning
    if do_sample:
        if "top_p" in gen_cfg: gen_kwargs["top_p"] = float(gen_cfg.get("top_p", 1.0))
        if "temperature" in gen_cfg: gen_kwargs["temperature"] = float(gen_cfg.get("temperature", 1.0))
        if "top_k" in gen_cfg: gen_kwargs["top_k"] = int(gen_cfg.get("top_k", 50))

    # 2) 加载原生 Qwen2.5-VL
    model_name = cfg["model"]["qwen_ckpt"]
    print(f"[Load Qwen (baseline)] {model_name}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
    device = model.device

    # 去掉不必要的采样参数，避免控制台 warning
    if not do_sample:
        gc = model.generation_config
        for k in ("temperature", "top_p", "top_k", "typical_p"):
            if hasattr(gc, k):
                try:
                    setattr(gc, k, None)
                except Exception:
                    pass

    # 3) 数据加载（与你现有训练/验证保持一致）
    #    default.yaml 中 data.val_sample_size=500, data.val_sample_seed 控制随机性
    prompt = gen_cfg.get("prompt", "Please describe this image in detail.")
    val_loader = get_coco_val_loader(cfg, sample=True)

    outputs = []
    pbar = tqdm(val_loader, total=len(val_loader), desc="[Qwen Baseline Inference]")

    for batch in pbar:
        pil = tensor_to_pil(batch["image"])
        image_id = int(batch["image_id"])

        # 4) 构造多模态消息 -> chat_template
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": pil},
                {"type": "text",  "text": prompt}
            ]}
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # 编码（让 processor 生成 pixel_values / image_grid_thw / input_ids 等）
        proc_inputs = processor(images=pil, text=chat_text, return_tensors="pt").to(device)

        # 记录输入长度，便于只解码“新 tokens”
        in_len = proc_inputs["input_ids"].shape[1]

        # 5) 直接调用 generate（不做任何 AAR/CDAR 处理）
        output = model.generate(
            input_ids=proc_inputs["input_ids"],
            attention_mask=proc_inputs.get("attention_mask", None),
            pixel_values=proc_inputs.get("pixel_values", None),
            image_grid_thw=proc_inputs.get("image_grid_thw", None),
            **gen_kwargs
        )
        seq = output.sequences if hasattr(output, "sequences") else output
        caption = decode_new_tokens(processor, seq, in_len)

        outputs.append({
            "image_id": image_id,
            "caption": caption
        })

    # 6) 保存
    if out_path is None:
        # 若未显式指定，优先用配置里的备用键名，否则给默认
        out_path = cfg.get("output", {}).get("caption_file_baseline",
                                             "captions_qwen_baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    print(f"[Save] baseline captions -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    run_infer_baseline(args.config, args.max_new_tokens, args.output)
