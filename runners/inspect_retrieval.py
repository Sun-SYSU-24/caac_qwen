# runners/inspect_retrieval.py
import os, sys, json, argparse, numpy as np
import matplotlib.pyplot as plt

def main(scores_npy: str, out_dir: str = "retrieval_out"):
    os.makedirs(out_dir, exist_ok=True)
    S = np.load(scores_npy)  # [N, N], 已 L2 归一化点乘 => 余弦
    N = S.shape[0]
    diag = S[np.arange(N), np.arange(N)]
    neg = S - np.eye(N)*diag.reshape(-1,1)
    neg_flat = neg.reshape(-1)
    neg_flat = neg_flat[neg_flat!=0]

    print(f"[info] S={S.shape}, pos_mean={diag.mean():.3f}, pos_std={diag.std():.3f}, "
          f"neg_mean={neg_flat.mean():.3f}, neg_std={neg_flat.std():.3f}")

    # 直方图
    plt.figure(figsize=(10,4))
    plt.hist(neg_flat, bins=100, alpha=0.5, label="neg", density=True)
    plt.axvline(diag.mean(), color="r", label=f"pos_mean={diag.mean():.3f}")
    plt.title("Similarity distribution (pos vs. neg)")
    plt.legend(); plt.grid(alpha=.3)
    plt.savefig(os.path.join(out_dir, "sim_hist.png"), dpi=160); plt.close()

    # 查看最难正样本（正样本分数最低）
    hard_idx = np.argsort(diag)[:20]
    with open(os.path.join(out_dir, "hard_positives.json"), "w") as f:
        json.dump({"hard_idx": hard_idx.tolist(),
                   "pos_scores": diag[hard_idx].tolist()}, f, indent=2)
    print(f"[save] sim_hist.png & hard_positives.json -> {out_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="retrieval_out/scores.npy")
    ap.add_argument("--out_dir", default="retrieval_out")
    args = ap.parse_args()
    main(args.scores, args.out_dir)
