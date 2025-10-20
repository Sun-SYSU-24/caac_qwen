# runners/valid_retrieval.py
import os, sys, json, argparse, math, numpy as np, torch
from tqdm import tqdm
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.qformer import QFormer
from models.vit_extractor import FrozenViTExtractor
from data.coco import COCOCaptionDataset
from transformers import CLIPImageProcessor

def _ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def collate_eval(batch):
    """
    评测专用：只返回 image (Tensor[B,3,H,W]) 和 image_id (list)，
    忽略 captions，避免 default_collate 在 list-of-lists 上报错。
    """
    import torch
    images = torch.stack([b["image"] for b in batch], dim=0)
    image_ids = [b["image_id"] for b in batch]
    return {"image": images, "image_id": image_ids}

def tensor_batch_to_pils(img_batch: torch.Tensor):
    # 把已经按 ImageNet 规范化的张量还原成 PIL
    IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
    IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
    from torchvision.transforms.functional import to_pil_image
    imgs = (img_batch.detach().cpu()*IMAGENET_STD + IMAGENET_MEAN).clamp(0,1)
    imgs_u8 = (imgs*255).byte()
    return [to_pil_image(imgs_u8[b]) for b in range(imgs_u8.size(0))]

@torch.no_grad()
def encode_images(vit, img_processor, dataset, device, batch_size=32):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_eval,   # ★ 关键修复
    )
    zs, img_ids = [], []
    for batch in tqdm(loader, desc="[Eval] encode images"):
        pils = tensor_batch_to_pils(batch["image"])
        px = img_processor(images=pils, return_tensors="pt")["pixel_values"].to(device)
        img_feats = vit.extract_features(px)["f_i"]   # [B, N_img_tokens, D_img]
        zs.append(img_feats.cpu())
        img_ids.extend(batch["image_id"])
    return zs, img_ids

@torch.no_grad()
def run_eval(config_path, ckpt_path, sample_size=5000, out_dir="retrieval_out",
             img_bs=32, txt_bs=256, chunk=512):
    _ensure_dir(out_dir)

    import yaml
    with open(config_path) as f: config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 模型 & 处理器 ---
    vit = FrozenViTExtractor(config["model"]["image_encoder"], device=device)
    img_processor = CLIPImageProcessor.from_pretrained(config["model"]["image_encoder"])

    qf_cfg = config["qformer"]
    qformer = QFormer(
        num_queries=qf_cfg["num_queries"], hidden_dim=qf_cfg["hidden_dim"],
        num_heads=qf_cfg["num_heads"], num_layers=qf_cfg["num_layers"],
        cross_every_n=qf_cfg["cross_every_n"], tau_c=float(qf_cfg.get("tau_c",0.2)),
        vocab=qf_cfg["vocab"], max_txt_len=qf_cfg["max_txt_len"],
        add_dec_token=qf_cfg["add_dec_token"], init_from_bert=qf_cfg["init_from_bert"],
        image_hidden_dim=config["model"]["image_hidden_dim"]
    ).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    qformer.load_state_dict(ckpt["qformer_state_dict"], strict=False)
    tokenizer = qformer.tokenizer
    print(f"[Eval] loaded ckpt: {ckpt_path}")

    # --- COCO Val 子集（固定采样）---
    val = COCOCaptionDataset(
        root=config["data"]["coco_root"],
        ann_file=config["data"]["val_ann"],
        image_dir=config["data"]["val_images"],
        sample_size=sample_size,
        seed=config["data"]["val_sample_seed"],
    )

    # 先把图像特征（clip-vision）编码出来；随后统一过 Q-Former 得到 z
    img_feats_list, img_ids = encode_images(vit, img_processor, val, device, batch_size=img_bs)

    # 组装文本池（每图 5 条 caption）
    all_caps, cap2img = [], []
    imgid2row = {img_id:i for i, img_id in enumerate(val.image_ids)}
    for img_id in val.image_ids:
        caps = val.image_captions[img_id]      # list of 5 captions
        all_caps.extend(caps)
        cap2img.extend([imgid2row[img_id]] * len(caps))
    cap2img = np.array(cap2img, dtype=np.int32)
    print(f"[Eval] N_img={len(val.image_ids)}, N_txt={len(all_caps)}")

    # --- 过 Q-Former 得到 Z (image) / T (text) ---
    Z_parts = []
    for img_feats in tqdm(img_feats_list, desc="[Eval] qformer image heads"):
        B = img_feats.size(0)
        dummy_ids = torch.full(
            (B,1),
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            device=device, dtype=torch.long
        )
        dummy_attn = torch.ones_like(dummy_ids)
        z, _ = qformer.encode_itc_embeddings(img_feats.to(device), dummy_ids, dummy_attn)
        Z_parts.append(z.cpu())
    Z = torch.cat(Z_parts, dim=0)   # [N_img, D]

    T_parts = []
    for i in tqdm(range(0, len(all_caps), txt_bs), desc="[Eval] qformer text heads"):
        batch_caps = all_caps[i:i+txt_bs]
        enc = tokenizer(batch_caps, padding="longest", truncation=True,
                        max_length=qf_cfg["max_txt_len"], return_tensors="pt")
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        dummy_img = torch.zeros((ids.size(0), 1, config["model"]["image_hidden_dim"]),
                                device=device, dtype=Z.dtype)
        _, t_vec = qformer.encode_itc_embeddings(dummy_img, ids, attn)
        T_parts.append(t_vec.cpu())
    T = torch.cat(T_parts, dim=0)   # [N_txt, D]

    # 保存向量以便复查
    torch.save({"Z":Z, "T":T, "cap2img":cap2img}, os.path.join(out_dir, "embeds.pt"))

    # --- COCO 标准 R@K ---
    metrics = compute_coco_recall(Z, T, cap2img, chunk)
    with open(os.path.join(out_dir, "retrieval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"[Eval] saved -> {os.path.join(out_dir,'retrieval_metrics.json')}")

def compute_coco_recall(Z, T, cap2img, chunk=512):
    """
    Z: [N_img, D], T: [N_txt, D] (L2-normalized), cap2img[j]=text j 所属的 img 索引
    i->t：对每张图，取它的 5 条 GT caption 的最小 rank 作为该图的 rank
    t->i：对每条 caption，GT 就是它所属的那张图
    """
    import torch.nn.functional as F
    Z = F.normalize(Z, dim=-1)
    T = F.normalize(T, dim=-1)
    N_img, N_txt = Z.size(0), T.size(0)

    # i->t ranks
    ranks_i2t = np.zeros(N_img, dtype=np.int32)
    for i in tqdm(range(0, N_img, chunk), desc="[Eval] i->t scores"):
        z = Z[i:i+chunk]                    # [c, D]
        S = z @ T.t()                       # [c, N_txt]
        order = torch.argsort(S, dim=1, descending=True).cpu().numpy()
        for r in range(order.shape[0]):
            img_idx = i + r
            gt_caps = np.where(cap2img == img_idx)[0]     # 该图的 5 个文本索引
            pos_ranks = [int(np.where(order[r] == j)[0][0]) for j in gt_caps]
            ranks_i2t[img_idx] = min(pos_ranks)

    # t->i ranks
    ranks_t2i = np.zeros(N_txt, dtype=np.int32)
    for j in tqdm(range(0, N_txt, chunk), desc="[Eval] t->i scores"):
        t = T[j:j+chunk]                    # [c, D]
        S = t @ Z.t()                       # [c, N_img]
        order = torch.argsort(S, dim=1, descending=True).cpu().numpy()
        for r in range(order.shape[0]):
            cap_idx = j + r
            gt_img = int(cap2img[cap_idx])
            ranks_t2i[cap_idx] = int(np.where(order[r] == gt_img)[0][0])

    def rec(ranks, K): return float((ranks < K).mean())

    metrics = {
        "N_img": int(N_img),
        "N_txt": int(N_txt),
        "i2t": {
            "R@1": rec(ranks_i2t, 1),
            "R@5": rec(ranks_i2t, 5),
            "R@10": rec(ranks_i2t, 10),
            "MR": float(ranks_i2t.mean()+1),
            "MRR": float((1.0/(ranks_i2t+1)).mean())
        },
        "t2i": {
            "R@1": rec(ranks_t2i, 1),
            "R@5": rec(ranks_t2i, 5),
            "R@10": rec(ranks_t2i, 10),
            "MR": float(ranks_t2i.mean()+1),
            "MRR": float((1.0/(ranks_t2i+1)).mean())
        }
    }
    return metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sample_size", type=int, default=5000)
    ap.add_argument("--out_dir", default="retrieval_out")
    ap.add_argument("--img_bs", type=int, default=32)
    ap.add_argument("--txt_bs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()
    run_eval(args.config, args.ckpt, args.sample_size, args.out_dir, args.img_bs, args.txt_bs, args.chunk)
