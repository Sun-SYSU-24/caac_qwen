# runners/train_qformer.py
"""
Stage-1: BLIP-2 风格 Q-Former 训练（冻结图像编码器，仅训练 Q-Former）
Loss: ITC(+ITM，可选 +ITG)
特性：
- Resume：--resume + --epochs_mode {extra,absolute}
- 梯度累积：--grad_accum_steps
- ITM 硬负样本：配置 itm_hard_neg.enable / from_epoch / pos_sim_threshold
- 训练日志：固定14列CSV + PNG曲线（列数稳定，避免列数不一致报错）
"""

import os, sys, yaml, argparse, random, csv, time, math
import numpy as np
import torch, torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from torchvision.transforms.functional import to_pil_image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.vit_extractor import FrozenViTExtractor
from models.qformer import QFormer
from data.coco import COCOCaptionDataset
from transformers import CLIPImageProcessor, get_cosine_schedule_with_warmup

# ---------------- 固定的 CSV 列定义（严禁改动列名/顺序） ----------------
CSV_COLUMNS = [
    "epoch","step","global_step",
    "lr","q_grad","q_norm","g_norm",
    "itc","itm","itg","total_loss",
    "scale","tau","pos_sim"
]

# ---------------- 工具函数 ----------------
IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)

def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def tensor_batch_to_pils(img_batch: torch.Tensor):
    """COCO Dataset 默认做了 torchvision Normalize，这里还原到 [0,1] 再转 PIL，交给 CLIP 预处理"""
    imgs = img_batch.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN
    imgs = imgs.clamp(0, 1)
    imgs_u8 = (imgs * 255).byte()
    return [to_pil_image(imgs_u8[b]) for b in range(imgs_u8.size(0))]

def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    image_ids = [b["image_id"] for b in batch]
    captions = [random.choice(b["captions"]) for b in batch]
    return {"image": images, "image_id": image_ids, "caption": captions}

def build_param_groups(model: QFormer, base_lr: float, weight_decay: float):
    """高LR给 queries / cross_attn / itm_head；embedding/LayerNorm/queries 不做 weight decay"""
    no_decay_substr = [
        "bias","LayerNorm.weight","layer_norm.weight","ln","norm",
        "tok_embed","embedding","embeddings","pos_embed","position_embedding","queries"
    ]
    high_lr_substr = ["queries","cross_attn","itm_head"]

    def match(name, keys): return any(k in name for k in keys)
    groups = dict(decay=[], nodecay=[], high_decay=[], high_nodecay=[])

    for n,p in model.named_parameters():
        if not p.requires_grad: 
            continue
        is_nodecay = match(n, no_decay_substr)
        is_high = match(n, high_lr_substr)
        if is_high and is_nodecay:   groups["high_nodecay"].append(p)
        elif is_high:                groups["high_decay"].append(p)
        elif is_nodecay:             groups["nodecay"].append(p)
        else:                        groups["decay"].append(p)

    high_mult = 5.0
    return [
        {"params": groups["decay"],        "lr": base_lr,           "weight_decay": weight_decay},
        {"params": groups["nodecay"],      "lr": base_lr,           "weight_decay": 0.0},
        {"params": groups["high_decay"],   "lr": base_lr*high_mult, "weight_decay": weight_decay},
        {"params": groups["high_nodecay"], "lr": base_lr*high_mult, "weight_decay": 0.0},
    ]

def ensure_csv_schema(csv_path: str, header=CSV_COLUMNS):
    """
    若已存在 CSV，检查首行表头是否与固定列一致。
    不一致则把旧文件旋转为 *_old_<ts>.csv，并重建新文件写入固定表头。
    """
    if not os.path.exists(csv_path):
        # 新建并写表头
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
        return

    # 读取第一行
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            first = next(reader, None)
    except Exception:
        first = None

    if first is None or first != header:
        ts = int(time.time())
        bak = f"{os.path.splitext(csv_path)[0]}_old_{ts}.csv"
        os.rename(csv_path, bak)
        print(f"[metrics] 发现历史 CSV 表头不一致 -> 旋转旧文件: {bak}")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)

def safe_write_csv_row(csv_path: str, row: dict):
    """严格按 CSV_COLUMNS 顺序写入，避免列不一致"""
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        row = {k: row.get(k, "") for k in CSV_COLUMNS}
        w.writerow(row)

def plot_curves(csv_path: str, out_png: str, title: str):
    """使用 numpy.genfromtxt，避免 pandas 依赖；列数严格按 CSV_COLUMNS 读取"""
    if not os.path.exists(csv_path): 
        return
    try:
        data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.size == 0:
            return
        step = data["global_step"]
        plt.figure(figsize=(13,8))
        # loss
        plt.subplot(3,1,1)
        for k in ["itc","itm","itg","total_loss"]:
            if k in data.dtype.names:
                plt.plot(step, data[k], label=k)
        plt.legend(); plt.xlabel("step"); plt.ylabel("loss"); plt.grid(alpha=0.3)
        # norms
        plt.subplot(3,1,2)
        for k in ["q_grad","g_norm","q_norm"]:
            if k in data.dtype.names:
                plt.plot(step, data[k], label=k)
        plt.legend(); plt.xlabel("step"); plt.ylabel("norm"); plt.grid(alpha=0.3)
        # lr + scale
        plt.subplot(3,1,3)
        if "lr" in data.dtype.names:
            plt.plot(step, data["lr"], label="lr")
        if "scale" in data.dtype.names:
            ax2 = plt.gca().twinx()
            ax2.plot(step, data["scale"], label="scale", color="tab:orange")
        plt.xlabel("step"); plt.ylabel("value"); plt.grid(alpha=0.3)
        plt.suptitle(title)
        plt.tight_layout(rect=[0,0,1,0.97])
        plt.savefig(out_png, dpi=160)
        plt.close()
        print(f"[可视化] {out_png}")
    except Exception as e:
        print(f"[可视化] 跳过绘图（CSV读失败）：{e}")

# ---------------- 主训练 ----------------
def train_qformer(config_path: str, **cli_args):
    # 1) 配置读取与 CLI 覆盖
    with open(config_path) as f:
        config = yaml.safe_load(f)

    tr = config.setdefault("training", {})
    if cli_args.get("epochs") is not None:       tr["epochs"] = int(cli_args["epochs"])
    if cli_args.get("lr") is not None:           tr["lr"] = float(cli_args["lr"])
    if cli_args.get("batch_size") is not None:   tr["batch_size"] = int(cli_args["batch_size"])
    if cli_args.get("grad_accum_steps") is not None: tr["grad_accum_steps"] = int(cli_args["grad_accum_steps"])

    # 默认值
    tr.setdefault("epochs", 2)
    tr.setdefault("lr", 3e-4)
    tr.setdefault("batch_size", 16)
    tr.setdefault("weight_decay", 0.01)
    tr.setdefault("log_interval", 10)
    tr.setdefault("warmup_steps", 1000)
    tr.setdefault("min_lr_ratio", 0.1)
    tr.setdefault("grad_accum_steps", 1)
    tr.setdefault("save_dir", "checkpoints")
    tr.setdefault("log_dir", os.path.join(tr["save_dir"], "logs"))
    tr.setdefault("freeze_text_steps", 0)

    # Loss 权重
    config.setdefault("loss", {})
    lw = config["loss"]
    lw.setdefault("itc", 1.0)
    lw.setdefault("itm", 0.25)
    lw.setdefault("itg", 0.0)  # 先不开 ITG，等 ITC 稳定后再开

    # ITM 硬负样本策略（默认关闭）
    itm_hard_cfg = config.setdefault("itm_hard_neg", {
        "enable": False,           # 手动开关
        "from_epoch": 2,           # >=该 epoch 打开
        "pos_sim_threshold": 0.20  # pos_sim 达阈值后可打开
    })
    # 也允许 CLI 用 --itm_hard_neg_on 强行开启/关闭
    if cli_args.get("itm_hard_neg_on") is not None:
        itm_hard_cfg["enable"] = bool(cli_args["itm_hard_neg_on"])

    # 可学习温标边界（scale=exp(logit_scale)）
    logit_scale_bounds = config.setdefault("logit_scale_bounds", [5.0, 50.0])  # 对应 τ ∈ [0.02, 0.2]

    # Resume & 训练轮数模式
    resume_path = cli_args.get("resume")
    epochs_mode = cli_args.get("epochs_mode", "extra")  # "extra" 或 "absolute"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[训练] 设备: {device}")

    # 2) 冻结图像编码器 + 预处理器
    print("[训练] 加载冻结图像编码器…")
    vit = FrozenViTExtractor(config["model"]["image_encoder"], device=device)
    img_processor = CLIPImageProcessor.from_pretrained(config["model"]["image_encoder"])

    # 3) 初始化 Q-Former
    print("[训练] 初始化 Q-Former…")
    qf_cfg = config["qformer"]
    qformer = QFormer(
        num_queries=qf_cfg["num_queries"], hidden_dim=qf_cfg["hidden_dim"],
        num_heads=qf_cfg["num_heads"], num_layers=qf_cfg["num_layers"],
        cross_every_n=qf_cfg["cross_every_n"], tau_c=float(qf_cfg.get("tau_c",0.2)),
        vocab=qf_cfg["vocab"], max_txt_len=qf_cfg["max_txt_len"],
        add_dec_token=qf_cfg["add_dec_token"], init_from_bert=qf_cfg["init_from_bert"],
        image_hidden_dim=config["model"]["image_hidden_dim"]
    ).to(device)

    # 4) Resume（可选）
    start_epoch = 0
    if resume_path:
        assert os.path.exists(resume_path), f"resume ckpt 不存在: {resume_path}"
        ckpt = torch.load(resume_path, map_location="cpu")
        missing, unexpected = qformer.load_state_dict(ckpt["qformer_state_dict"], strict=False)
        print(f"[Resume] loaded: {resume_path}")
        if len(missing)>0 or len(unexpected)>0:
            print(f"[Resume] missing={len(missing)} unexpected={len(unexpected)}（仅提示，不一定是问题）")
        start_epoch = int(ckpt.get("epoch", 0))
        print(f"[Resume] 上次完成到 epoch = {start_epoch}")

    # 5) Epoch 安排
    if epochs_mode not in ["extra","absolute"]:
        epochs_mode = "extra"
    if epochs_mode == "extra":
        total_epochs = start_epoch + int(tr["epochs"])
    else:  # absolute
        total_epochs = int(tr["epochs"])
        if total_epochs <= start_epoch:
            print(f"[警告] absolute 模式且目标 epoch({total_epochs}) <= 已完成({start_epoch})，无需继续。")
            return
    remain_epochs = total_epochs - start_epoch
    print(f"[计划] 将再训练 {remain_epochs} 个 epoch（总目标到 epoch {total_epochs}）")

    # 6) Optimizer / Scheduler
    optimizer = optim.AdamW(
        build_param_groups(qformer, tr["lr"], tr["weight_decay"]),
        betas=(0.9,0.98), eps=1e-8
    )

    # 7) 数据
    print("[训练] 加载 COCO 训练数据…")
    dataset = COCOCaptionDataset(root=config["data"]["coco_root"],
                                 ann_file=config["data"]["train_ann"],
                                 image_dir=config["data"]["train_images"])
    loader = DataLoader(dataset, batch_size=int(tr["batch_size"]), shuffle=True,
                        num_workers=4, pin_memory=True, collate_fn=collate_fn)

    # 8) 训练步数、warmup & min_lr
    updates_per_epoch = (len(loader) + int(tr["grad_accum_steps"]) - 1) // int(tr["grad_accum_steps"])
    total_updates = max(1, remain_epochs * updates_per_epoch)
    warmup_steps = min(int(tr["warmup_steps"]), max(10, total_updates // 10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_updates)
    min_lr = float(tr["lr"]) * float(tr["min_lr_ratio"])

    # 9) 输出路径 + 日志表头自检
    save_dir = ensure_dir(tr["save_dir"])
    log_dir = ensure_dir(tr["log_dir"])
    viz_dir = ensure_dir(os.path.join(save_dir, "viz"))
    csv_path = os.path.join(log_dir, "train_metrics.csv")
    ensure_csv_schema(csv_path, CSV_COLUMNS)  # ★★★ 关键：自动旋转旧的15列表头文件

    tokenizer = qformer.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # 10) 主循环
    global_step = 0
    freeze_text_steps = int(tr.get("freeze_text_steps", 0))
    grad_accum = int(tr.get("grad_accum_steps", 1))
    pos_sim_ma = None  # 指标的指数滑动（用于 ITM 硬负样本闸门）

    for e in range(start_epoch, total_epochs):
        qformer.train()
        total_itc = total_itm = total_itg = 0.0

        pbar = tqdm(loader, desc=f"Epoch {e+1}/{total_epochs}")
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar):
            # --- 图像预处理 + 冻结提特征 ---
            with torch.no_grad():
                pils = tensor_batch_to_pils(batch["image"])
                px = img_processor(images=pils, return_tensors="pt")["pixel_values"].to(device)
                img_feats = vit.extract_features(px)["f_i"]  # [B, N, D_img]

            # --- 文本编码 ---
            caps = batch["caption"]; B = len(caps)
            enc = tokenizer(caps, padding="longest", truncation=True,
                            max_length=config["qformer"]["max_txt_len"], return_tensors="pt")
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)

            # --- ITC ---
            out_itc = qformer.forward_itc(img_feats, ids, attn)

            # --- ITM（基础 or 硬负样本）---
            use_hard = False
            if itm_hard_cfg.get("enable", False):
                cond_epoch = (e+1) >= int(itm_hard_cfg.get("from_epoch", 1))
                cond_possim = (pos_sim_ma is not None) and (pos_sim_ma >= float(itm_hard_cfg.get("pos_sim_threshold", 0.2)))
                use_hard = cond_epoch or cond_possim

            if use_hard and B >= 4:
                with torch.no_grad():
                    z_vec, t_vec = qformer.encode_itc_embeddings(img_feats, ids, attn)  # [B,D],[B,D]
                    sims = F.normalize(z_vec, dim=-1) @ F.normalize(t_vec, dim=-1).t()
                    sims.fill_diagonal_(-1e4)
                    neg_idx = sims.argmax(dim=1)
                out_itm = qformer.forward_itm_pair(img_feats, ids, attn, ids[neg_idx], attn[neg_idx])
            else:
                out_itm = qformer.forward_itm(img_feats, ids, attn)

            # --- ITG（可选）---
            if float(lw["itg"]) > 0.0:
                if config["qformer"]["add_dec_token"]:
                    dec_id = tokenizer.convert_tokens_to_ids("[DEC]")
                    dec_prefix = torch.full((B,1), dec_id, device=device, dtype=torch.long)
                    enc2 = tokenizer(caps, padding="longest", truncation=True,
                                     max_length=config["qformer"]["max_txt_len"]-1, return_tensors="pt")
                    ids_itg = torch.cat([dec_prefix, enc2["input_ids"].to(device)], dim=1)
                    attn_itg = torch.cat([torch.ones(B,1,device=device,dtype=torch.long),
                                          enc2["attention_mask"].to(device)], dim=1)
                else:
                    ids_itg, attn_itg = ids, attn
                out_itg = qformer.forward_itg(img_feats, ids_itg, attn_itg, pad_id)
                itg_loss = out_itg["loss_itg"]
            else:
                itg_loss = torch.tensor(0.0, device=device)

            # --- 总损失 & 反传（梯度累积）---
            loss = float(lw["itc"])*out_itc["loss_itc"] + float(lw["itm"])*out_itm["loss_itm"] + float(lw["itg"])*itg_loss
            (loss / grad_accum).backward()

            # 冻结文本嵌入若干前期步
            if freeze_text_steps > 0 and global_step < freeze_text_steps:
                for n, p in qformer.named_parameters():
                    if ("tok_embed" in n) or ("lm_head" in n):
                        if p.grad is not None:
                            p.grad.zero_()

            if (step+1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(qformer.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # 夹紧温标 & LR 下限
                with torch.no_grad():
                    lo, hi = float(logit_scale_bounds[0]), float(logit_scale_bounds[1])
                    qformer.logit_scale.data.clamp_(math.log(lo), math.log(hi))
                    for g in optimizer.param_groups:
                        g["lr"] = max(g["lr"], min_lr)

            # --- 统计/打印 ---
            total_itc += out_itc["loss_itc"].item()
            total_itm += out_itm["loss_itm"].item()
            total_itg += float(itg_loss.item()) if float(lw["itg"])>0 else 0.0

            if (step+1) % int(tr["log_interval"]) == 0:
                # queries 的梯度/范数
                q_param = next(p for n,p in qformer.named_parameters() if "queries" in n)
                q_gnorm = (q_param.grad.norm().item() if q_param.grad is not None else 0.0)
                q_pnorm = q_param.data.norm().item()
                total_gnorm = (torch.norm(torch.stack([p.grad.norm()
                                  for p in qformer.parameters() if p.grad is not None]), p=2).item()
                               if any(p.grad is not None for p in qformer.parameters()) else 0.0)

                # 温标与 τ
                scale_now = qformer.logit_scale.detach().exp().item()
                tau_now = 1.0 / max(scale_now, 1e-12)

                # 小子批正样本余弦相似度（衡量表征对齐）
                with torch.no_grad():
                    Bs = min(8, img_feats.size(0))
                    z_dbg, t_dbg = qformer.encode_itc_embeddings(img_feats[:Bs], ids[:Bs], attn[:Bs])
                    pos_sim = F.cosine_similarity(F.normalize(z_dbg,dim=-1),
                                                  F.normalize(t_dbg,dim=-1), dim=-1).mean().item()
                    # EMA
                    if pos_sim_ma is None: pos_sim_ma = pos_sim
                    else: pos_sim_ma = 0.9*pos_sim_ma + 0.1*pos_sim

                # 写 CSV
                lr_show = optimizer.param_groups[0]["lr"]
                csv_row = {
                    "epoch": e+1, "step": step+1, "global_step": global_step,
                    "lr": lr_show, "q_grad": q_gnorm, "q_norm": q_pnorm, "g_norm": total_gnorm,
                    "itc": float(out_itc["loss_itc"].item()),
                    "itm": float(out_itm["loss_itm"].item()),
                    "itg": float(itg_loss.item()) if float(lw["itg"])>0 else 0.0,
                    "total_loss": float(loss.item()),
                    "scale": scale_now, "tau": tau_now, "pos_sim": pos_sim,
                }
                safe_write_csv_row(csv_path, csv_row)

                # 进度条打印
                pbar.set_postfix({
                    "lr": f"{lr_show:.2e}",
                    "q|g|": f"{q_gnorm:.2e}",
                    "|q|": f"{q_pnorm:.1f}",
                    "∥g∥": f"{total_gnorm:.2f}",
                    "itc": f"{out_itc['loss_itc'].item():.3f}",
                    "itm": f"{out_itm['loss_itm'].item():.3f}",
                    "itg": f"{(itg_loss.item() if float(lw['itg'])>0 else 0.0):.3f}",
                    "τ": f"{tau_now:.3f}",
                    "pos": f"{pos_sim:.3f}",
                })

        # --- 每个 epoch 结束：统计、绘图、保存 ---
        denom = max(1, len(loader))
        print(f"\n[Epoch {e+1}] ITC={total_itc/denom:.4f} | ITM={total_itm/denom:.4f} | ITG={(total_itg/denom if float(lw['itg'])>0 else 0.0):.4f}")
        out_png = os.path.join(save_dir, "viz", f"train_curves_epoch{e+1}.png")
        plot_curves(csv_path, out_png, f"Training Curves (epoch {e+1})")

        tok_dir = os.path.join(save_dir, f"tokenizer_epoch{e+1}")
        os.makedirs(tok_dir, exist_ok=True)
        qformer.tokenizer.save_pretrained(tok_dir)

        ckpt = {
            "epoch": e+1,
            "qformer_state_dict": qformer.state_dict(),
            "tokenizer_name": getattr(qformer.tokenizer, "name_or_path", qformer.tokenizer.__class__.__name__),
            "tokenizer_dir": tok_dir,
            "config": config
        }
        ckpt_path = os.path.join(save_dir, f"qformer_stage1_epoch{e+1}.pth")
        torch.save(ckpt, ckpt_path)
        print(f"[保存] {ckpt_path}\n[保存] Tokenizer -> {tok_dir}")

    print("[训练] 完成！")

# ---------------- CLI ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=str)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--grad_accum_steps", type=int, help="梯度累积步数（等效增大batch）")
    ap.add_argument("--resume", type=str, help="断点继续 ckpt 路径（qformer_stage1_epochX.pth）")
    ap.add_argument("--epochs_mode", type=str, default="extra", choices=["extra","absolute"],
                    help="extra=在resume后的epoch基础上再训练N轮；absolute=直接训练到目标epochs")
    ap.add_argument("--itm_hard_neg_on", type=int, help="1/0 强制开/关 ITM硬负样本（覆盖配置）")
    args = ap.parse_args()
    train_qformer(
        config_path=args.config,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        resume=args.resume,
        epochs_mode=args.epochs_mode,
        itm_hard_neg_on=args.itm_hard_neg_on,
    )
