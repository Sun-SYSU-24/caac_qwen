# runners/infer_caption.py
"""
基线推理（无 AAR/CDAR）：使用 Qwen2.5-VL 直接为 COCO val 采样图像生成描述
- 读取 configs/default.yaml 的 generation 配置
- 依赖 data.coco.get_coco_val_loader 取样 (val_sample_size)
- 输出 captions 到 config['output']['caption_file']
"""

import os, sys, json, yaml, argparse
from tqdm import tqdm
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.coco import get_coco_val_loader

# 官方模型名：Qwen2_5_VLForConditionalGeneration
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# ---------------- utils ----------------
def tensor_to_pil(img):
    """
    将任意维的 torch.Tensor 转为 PIL:
    - 自动去掉前导 batch 维直到 3 维
    - 支持 [C,H,W] / [H,W,C]
    - 自动去标准化 ImageNet（若检测到值不在 [0,1]）
    """
    from torchvision.transforms.functional import to_pil_image
    import torch

    if not isinstance(img, torch.Tensor):
        raise TypeError(f"expect Tensor, got {type(img)}")

    x = img.detach().cpu()
    # 剥离所有前导 batch 维，直到 3 维
    while x.ndim > 3:
        x = x[0]

    # 若是 [H,W,C] -> 转为 [C,H,W]
    if x.ndim == 3 and x.shape[-1] == 3 and x.shape[0] != 3:
        x = x.permute(2, 0, 1).contiguous()

    # 现在应是 [C,H,W]
    if x.ndim != 3 or x.shape[0] not in (1, 3):
        raise ValueError(f"expect 3D CHW or HWC image, got shape {tuple(x.shape)}")

    # 若已是 uint8 直接转
    if x.dtype == torch.uint8:
        return to_pil_image(x)

    # 需要归一化处理到 [0,1] 再转 uint8
    # 经验：如果 min<0 或 max>1，视为 ImageNet 标准化过；做反标准化
    if x.min().item() < 0.0 or x.max().item() > 1.0:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        if x.shape[0] == 1:
            # 灰度图兜底：简单 clamp
            x = x.clamp(0, 1)
        else:
            x = (x * std + mean).clamp(0, 1)

    x = (x * 255.0).round().to(torch.uint8)
    return to_pil_image(x)

# ---------------- main ----------------
def run_infer(config_path: str, qformer_ckpt: str = None, max_new_tokens: int = None):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    gen_cfg = config.get("generation", {})
    if max_new_tokens is None:
        max_new_tokens = int(gen_cfg.get("max_new_tokens", 128))
    prompt = gen_cfg.get("prompt", "Please describe this image in detail.")
    do_sample = bool(gen_cfg.get("do_sample", False))
    temperature = float(gen_cfg.get("temperature", 1.0))
    top_p = float(gen_cfg.get("top_p", 1.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Infer] device: {device}")

    # 仅基线：加载 Qwen2.5-VL
    qwen_ckpt = config["model"]["qwen_ckpt"]
    print(f"[Infer] load Qwen: {qwen_ckpt}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_ckpt, torch_dtype=torch.float16 if device.type=="cuda" else torch.float32
    ).to(device).eval()
    # 如需保持与旧 slow 处理器一致（消除提示），可传 use_fast=False：
    processor = AutoProcessor.from_pretrained(qwen_ckpt)  # , use_fast=False

    # dataloader（采样 val_sample_size）
    loader = get_coco_val_loader(config, sample=True, batch_size=1, num_workers=2)

    results = []
    for batch in tqdm(loader, desc="[Infer]"):
        # batch["image"] 可能是 [B, C, H, W] 或带更多维，统一转回 PIL
        pil_img = tensor_to_pil(batch["image"])

        # Qwen2.5-VL Instruct 风格输入
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text",  "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = processor(
            images=pil_img,
            text=text,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p
            )

        caption = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        image_id = int(batch["image_id"][0])
        results.append({"image_id": image_id, "caption": caption})

    # 保存
    out_file = config["output"].get("caption_file", "captions_output_none.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[Infer] saved -> {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--qformer_ckpt", type=str, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    args = ap.parse_args()

    # 当前脚本是“无干预基线”，传入的 qformer_ckpt 不使用（保留参数是为了与后续 AAR/CDAR 版本兼容）
    run_infer(args.config, args.qformer_ckpt, args.max_new_tokens)
