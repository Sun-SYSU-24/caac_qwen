# viz/patch_similarity.py
import os, sys, argparse, torch, numpy as np, cv2
from tqdm import tqdm
from torchvision.transforms.functional import to_pil_image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.vit_extractor import FrozenViTExtractor
from models.qformer import QFormer
from data.coco import COCOCaptionDataset
from transformers import CLIPImageProcessor
import torch.nn.functional as F

def tensor_to_pil(img):
    IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
    IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
    img = img*IMAGENET_STD+IMAGENET_MEAN
    img = img.clamp(0,1); img = (img*255).byte()
    return to_pil_image(img.cpu())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", default="viz_topk")
    ap.add_argument("--num", type=int, default=20)
    args = ap.parse_args()

    import yaml
    with open(args.config) as f: cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    vit = FrozenViTExtractor(cfg["model"]["image_encoder"], device=device)
    img_proc = CLIPImageProcessor.from_pretrained(cfg["model"]["image_encoder"])
    qf_cfg = cfg["qformer"]
    qformer = QFormer(
        num_queries=qf_cfg["num_queries"], hidden_dim=qf_cfg["hidden_dim"],
        num_heads=qf_cfg["num_heads"], num_layers=qf_cfg["num_layers"],
        cross_every_n=qf_cfg["cross_every_n"], tau_c=float(qf_cfg.get("tau_c",0.2)),
        vocab=qf_cfg["vocab"], max_txt_len=qf_cfg["max_txt_len"],
        add_dec_token=qf_cfg["add_dec_token"], init_from_bert=False,
        image_hidden_dim=cfg["model"]["image_hidden_dim"]
    ).to(device).eval()

    # load ckpt
    sd = torch.load(args.ckpt, map_location="cpu")["qformer_state_dict"]
    qformer.load_state_dict(sd, strict=False)

    ds = COCOCaptionDataset(root=cfg["data"]["coco_root"],
                            ann_file=cfg["data"]["val_ann"],
                            image_dir=cfg["data"]["val_images"],
                            sample_size=args.num, seed=42)
    for i in tqdm(range(len(ds)), desc="[Viz]"):
        item = ds[i]
        img = item["image"].unsqueeze(0).to(device)
        cap = item["captions"][0]
        with torch.no_grad():
            pil = tensor_to_pil(item["image"])
            px = img_proc(images=pil, return_tensors="pt")["pixel_values"].to(device)
            out = vit.extract_features(px)             # f_i: [1,N,D_img]
            f_i = out["f_i"]
            # 文本编码
            enc = qformer.tokenizer([cap], padding="longest", truncation=True,
                                    max_length=qf_cfg["max_txt_len"], return_tensors="pt")
            ids = enc["input_ids"].to(device); attn = enc["attention_mask"].to(device)
            z, _ = qformer.encode_itc_embeddings(f_i, ids, attn)  # [1,D]
            z = F.normalize(z, dim=-1)      # 图像向量
            # 将视觉特征投到 hidden_dim：用第一个带 cross 的块的 proj_kv
            cross_blk = next(b for b in qformer.blocks if hasattr(b, "proj_kv"))
            kv = cross_blk.proj_kv(f_i)     # [1,N,D]
            kv = F.normalize(kv, dim=-1)
            sim = (z @ kv.transpose(1,2)).squeeze(0).squeeze(0)   # [N]
            # 构网格（CLIP ViT-L/14 224px -> 16x16）
            H = W = int(np.sqrt(sim.numel()))
            sim2d = sim.view(H, W).float().cpu().numpy()
            sim2d = (sim2d - sim2d.min())/(sim2d.max()-sim2d.min()+1e-6)
            # 生成叠加图
            im = np.array(pil.convert("RGB"))[:,:,::-1]  # BGR
            heat = cv2.applyColorMap((sim2d*255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.resize(heat, (im.shape[1], im.shape[0]))
            overlay = cv2.addWeighted(im, 0.6, heat, 0.4, 0)
            cv2.imwrite(os.path.join(args.out_dir, f"viz_{i:03d}.png"), overlay)

    print(f"[Viz] saved -> {args.out_dir}")

if __name__ == "__main__":
    main()
