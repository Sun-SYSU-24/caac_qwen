# models/qformer.py
"""
BLIP-2 风格 Q-Former：
- Queries 与 Text 共享一套 Transformer 块
- 每隔 n 层给 Query 加一次 Cross-Attn (K/V=冻结图像特征)
- 三种注意力掩码：
  * ITC: Unimodal（Q↔T 互相不可见）
  * ITM: Bi-directional（Q 与 T 全互见）
  * ITG: Multimodal-Causal（Q看Q；T可看全部Q + T 内部因果）
- 三个训练目标：ITC / ITM / ITG
"""

from typing import Optional, Tuple, Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


# ---------- 掩码构造 ----------

def _build_attn_mask(mask_type: str, q_len: int, t_len: int, device, dtype) -> torch.Tensor:
    """
    返回加性掩码 (允许=0，屏蔽=-inf)，形状 [S, S]，S=q_len+t_len
    dtype 与输入保持一致，以避免半精度下的数值退化。
    """
    S = q_len + t_len
    m = torch.zeros(S, S, device=device, dtype=dtype)
    qs, ts = slice(0, q_len), slice(q_len, q_len + t_len)

    if mask_type == "itc":
        # Q↔T 互不可见；Q↔Q、T↔T 全互看
        m[qs, ts] = float("-inf")
        m[ts, qs] = float("-inf")

    elif mask_type == "itm":
        # 全互看，不做处理
        pass

    elif mask_type == "itg":
        # Q行：可看 Q，不可看 T
        m[qs, ts] = float("-inf")
        # T行：可看全部 Q；T 内部因果遮罩（只能看历史含自身）
        tri = torch.triu(torch.ones((t_len, t_len), device=device, dtype=torch.bool), diagonal=1)
        # 不能直接 m[ts, ts][tri] = -inf，否则会产生视图拷贝警告；用索引方式赋值
        idx_i, idx_j = tri.nonzero(as_tuple=True)
        m[q_len + idx_i, q_len + idx_j] = float("-inf")
    else:
        raise ValueError(f"unknown mask_type={mask_type}")

    return m


# ---------- Transformer Block ----------

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, cross: bool, img_dim: int):
        super().__init__()
        self.cross = cross

        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.ln2 = nn.LayerNorm(hidden_dim)

        if cross:
            # 仅 Query ← Image 的 Cross-Attn
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
            )
            self.ln_cross = nn.LayerNorm(hidden_dim)
            self.proj_kv = nn.Linear(img_dim, hidden_dim, bias=False)

    def forward(
        self,
        h_q: torch.Tensor,              # [B, Q, D]
        h_t: torch.Tensor,              # [B, T, D]
        attn_mask: torch.Tensor,        # [S, S]  (S=Q+T)  additive mask
        key_padding_mask: torch.Tensor, # [B, S]  bool
        img_feats: Optional[torch.Tensor] = None   # [B, N_img, D_img]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Q, D = h_q.shape
        T = h_t.shape[1]
        S = Q + T

        # 确保 mask dtype/device 与输入一致
        attn_mask = attn_mask.to(h_q.dtype).to(h_q.device)
        key_padding_mask = key_padding_mask.to(torch.bool)

        # 自注意
        h = torch.cat([h_q, h_t], dim=1)  # [B, S, D]
        h2, _ = self.self_attn(
            h, h, h,
            attn_mask=attn_mask,               # [S, S]
            key_padding_mask=key_padding_mask  # [B, S]
        )
        h = self.ln1(h + h2)
        h = self.ln2(h + self.ffn(h))

        # 拆回
        h_q, h_t = h[:, :Q, :], h[:, Q:, :]

        # 可选 Cross-Attn：仅 Query ← Image
        if self.cross:
            assert img_feats is not None, "cross-attn 需要 img_feats"
            kv = self.proj_kv(img_feats)         # [B, N_img, D]
            q2, _ = self.cross_attn(h_q, kv, kv)
            h_q = self.ln_cross(h_q + q2)

        return h_q, h_t


# ---------- Q-Former 主体 ----------

class QFormer(nn.Module):
    def __init__(
        self,
        num_queries: int = 32,
        hidden_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        cross_every_n: int = 2,
        tau_c: float = 0.07,                 # 仅用于初始化 logit_scale
        vocab: str = "bert-base-uncased",
        max_txt_len: int = 64,
        add_dec_token: bool = True,
        init_from_bert: bool = False,
        image_hidden_dim: int = 1024
    ):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.max_txt_len = max_txt_len
        self.add_dec_token = add_dec_token

        # 可学习温标：logit_scale = log(1/τ)，初始化为 τ=tau_c
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / float(tau_c)), dtype=torch.float))

        # 查询参数
        self.queries = nn.Parameter(torch.randn(num_queries, hidden_dim))

        # 文本嵌入（BERT 词表）
        self.tokenizer = AutoTokenizer.from_pretrained(vocab, use_fast=True)
        if add_dec_token and "[DEC]" not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"additional_special_tokens": ["[DEC]"]})
        self.vocab_size = len(self.tokenizer)

        self.tok_embed = nn.Embedding(self.vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_txt_len, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, self.vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight  # 权重共享

        # Transformer blocks（交替插入 Cross-Attn）
        blocks = []
        for i in range(num_layers):
            use_cross = (i % cross_every_n == 0)
            blocks.append(TransformerBlock(hidden_dim, num_heads, use_cross, image_hidden_dim))
        self.blocks = nn.ModuleList(blocks)

        # ITM 分类头：对每个 query 2 类，最后平均
        self.itm_head = nn.Linear(hidden_dim, 2)

        # 末端 LayerNorm
        self.q_ln = nn.LayerNorm(hidden_dim)
        self.t_ln = nn.LayerNorm(hidden_dim)

        if init_from_bert:
            self._init_from_bert_weights("bert-base-uncased")
            print("[QFormer] initialized from bert-base-uncased")

    @torch.no_grad()
    def encode_itc_embeddings(
        self,
        img_feats: torch.Tensor,         # [B, N_img, D_img]  冻结视觉特征
        input_ids: torch.Tensor,         # [B, T]
        attention_mask: torch.Tensor     # [B, T]  (1=有效, 0=pad)
    ):
        """
        用 'itc' 掩码前向，得到用于检索的 (z, t) 向量（均已 L2 归一化）
        - z: [B, D]  -> 图像向量（由 queries 平均池化）
        - t: [B, D]  -> 文本向量（取文本 CLS 位置）
        """
        device = input_ids.device
        B, T = input_ids.shape
        q = self._init_states(B, device)
        t_states = self._embed_text(input_ids)

        pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
        pad_t = attention_mask == 0
        key_pad = torch.cat([pad_q, pad_t], dim=1)  # [B, Q+T]

        hq, ht = self._run_transformer(q, t_states, "itc", key_pad, img_feats)

        # 图像向量：queries mean-pool，再 L2 归一化
        z = torch.nn.functional.normalize(hq.mean(dim=1), dim=-1)

        # 文本向量：取 CLS（index=0），再 L2 归一化
        t_vec = torch.nn.functional.normalize(ht[:, 0, :], dim=-1)
        return z, t_vec

    def _init_states(self, B: int, device=None) -> torch.Tensor:
        """
        根据 batch 大小复制可学习 queries，得到 [B, Q, D]。
        用 repeat 而不是 expand，避免某些 fused MHA 路径上广播视图不回传梯度。
        """
        if device is None:
            device = self.queries.device
        return self.queries.to(device).unsqueeze(0).repeat(B, 1, 1).contiguous()

    # ---------- 编码辅助 ----------

    def _embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        return self.tok_embed(input_ids) + self.pos_embed(pos_ids)

    def _init_queries(self, B: int, device) -> torch.Tensor:
        # 用 repeat（不是 expand），避免广播视图造成梯度不回传到 leaf-param
        return self.queries.unsqueeze(0).repeat(B, 1, 1).to(device)

    def _run_transformer(
        self,
        q_states: torch.Tensor,            # [B, Q, D]
        t_states: torch.Tensor,            # [B, T, D]
        mask_type: str,
        key_padding_mask: torch.Tensor,    # [B, Q+T]  (bool)
        img_feats: torch.Tensor            # [B, N_img, D_img]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Q, D = q_states.shape
        T = t_states.shape[1]
        device, dtype = q_states.device, q_states.dtype

        attn_mask = _build_attn_mask(mask_type, Q, T, device=device, dtype=dtype)  # [S,S]

        hq, ht = q_states, t_states
        for blk in self.blocks:
            hq, ht = blk(hq, ht, attn_mask, key_padding_mask, img_feats)
        return self.q_ln(hq), self.t_ln(ht)

    # 供训练脚本调试曲线：返回 ITC 对齐用的 z/t（归一化前的向量）
    @torch.no_grad()
    def _encode_itc_embeddings(
        self, img_feats: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = input_ids.shape[0]
        device = input_ids.device
        q = self._init_queries(B, device)
        t = self._embed_text(input_ids)

        pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
        pad_t = attention_mask == 0
        key_pad = torch.cat([pad_q, pad_t], dim=1)

        hq, ht = self._run_transformer(q, t, "itc", key_pad, img_feats)
        # 文本向量：CLS；图像向量：Query 均值
        t_cls = ht[:, 0, :]
        z = hq.mean(dim=1)
        return z, t_cls
    
    def forward_itm_pair(self, img_feats, pos_input_ids, pos_attn, neg_input_ids, neg_attn):
        """给定正/负文本对，做 ITM 二分类"""
        B = pos_input_ids.shape[0]; device = pos_input_ids.device
        def _score(input_ids, attn_mask):
            q = self._init_states(B, device)
            t = self._embed_text(input_ids)
            pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
            pad_t = attn_mask == 0
            key_pad = torch.cat([pad_q, pad_t], dim=1)
            hq, _ = self._run_transformer(q, t, "itm", key_pad, img_feats)
            logits_each_q = self.itm_head(hq)      # [B,Q,2]
            return logits_each_q.mean(dim=1)       # [B,2]

        logits_pos = _score(pos_input_ids, pos_attn)
        logits_neg = _score(neg_input_ids, neg_attn)
        labels_pos = torch.ones(B, dtype=torch.long, device=device)
        labels_neg = torch.zeros(B, dtype=torch.long, device=device)
        loss = 0.5*(F.cross_entropy(logits_pos, labels_pos)+F.cross_entropy(logits_neg, labels_neg))
        return {"loss_itm": loss}

    # ---------- 三个目标 ----------

    def forward_itc(
        self,
        img_feats: torch.Tensor,            # [B, N_img, D_img]
        input_ids: torch.Tensor,            # [B, T]
        attention_mask: torch.Tensor        # [B, T] (1=valid, 0=pad)
    ) -> Dict[str, torch.Tensor]:
        B = input_ids.shape[0]
        device = input_ids.device

        q = self._init_queries(B, device)
        t = self._embed_text(input_ids)

        pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
        pad_t = attention_mask == 0
        key_pad = torch.cat([pad_q, pad_t], dim=1)

        hq, ht = self._run_transformer(q, t, "itc", key_pad, img_feats)

        # 文本向量：CLS；图像向量：Query 均值
        t_vec = F.normalize(ht[:, 0, :], dim=-1)
        z_vec = F.normalize(hq.mean(dim=1), dim=-1)

        scale = self.logit_scale.exp().clamp(1e-2, 1e2)  # 学习到的 1/τ
        logits = scale * (z_vec @ t_vec.t())             # [B, B]

        labels = torch.arange(B, device=device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return {"loss_itc": loss}

    def forward_itm(
        self,
        img_feats: torch.Tensor,
        pos_input_ids: torch.Tensor, pos_attn: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        ITM：正样本（图像-文本对）与批内负样本（roll 一下文本）
        """
        B = pos_input_ids.shape[0]
        device = pos_input_ids.device

        neg_input_ids = torch.roll(pos_input_ids, shifts=1, dims=0)
        neg_attn = torch.roll(pos_attn, shifts=1, dims=0)

        def _score(ids, attn_mask):
            q = self._init_queries(B, device)
            t = self._embed_text(ids)
            pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
            pad_t = attn_mask == 0
            key_pad = torch.cat([pad_q, pad_t], dim=1)
            hq, _ = self._run_transformer(q, t, "itm", key_pad, img_feats)
            logits_each_q = self.itm_head(hq)       # [B,Q,2]
            return logits_each_q.mean(dim=1)        # [B,2]

        logits_pos = _score(pos_input_ids, pos_attn)
        logits_neg = _score(neg_input_ids, neg_attn)

        labels_pos = torch.ones(B, dtype=torch.long, device=device)
        labels_neg = torch.zeros(B, dtype=torch.long, device=device)
        loss = 0.5 * (F.cross_entropy(logits_pos, labels_pos) +
                      F.cross_entropy(logits_neg, labels_neg))
        return {"loss_itm": loss}

    def forward_itg(
        self,
        img_feats: torch.Tensor,
        dec_input_ids: torch.Tensor, dec_attn: torch.Tensor, pad_token_id: int
    ) -> Dict[str, torch.Tensor]:
        """
        ITG：多模态自回归（首 token 可用 [DEC]）
        """
        B, T = dec_input_ids.shape
        device = dec_input_ids.device

        q = self._init_queries(B, device)
        t = self._embed_text(dec_input_ids)

        pad_q = torch.zeros(B, self.num_queries, dtype=torch.bool, device=device)
        pad_t = dec_attn == 0
        key_pad = torch.cat([pad_q, pad_t], dim=1)

        hq, ht = self._run_transformer(q, t, "itg", key_pad, img_feats)
        logits = self.lm_head(ht)  # [B, T, V]

        # next-token 交叉熵（忽略 PAD 与首 token 的 label）
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = dec_input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=pad_token_id
        )
        return {"loss_itg": loss}

    # ---------- 可选：BERT 初始化 ----------

    def _init_from_bert_weights(self, bert_ckpt: str = "bert-base-uncased"):
        from transformers import BertModel
        bert = BertModel.from_pretrained(bert_ckpt)
        be = bert.embeddings
        enc = bert.encoder

        # 词向量/位置向量
        with torch.no_grad():
            self.tok_embed.weight[:be.word_embeddings.weight.shape[0]].copy_(
                be.word_embeddings.weight
            )
            max_pos = min(self.pos_embed.weight.shape[0], be.position_embeddings.weight.shape[0])
            self.pos_embed.weight[:max_pos].copy_(be.position_embeddings.weight[:max_pos])

        # 拷贝自注意 + FFN + LayerNorm
        n = min(len(self.blocks), len(enc.layer))
        for i in range(n):
            blk = self.blocks[i]
            bl = enc.layer[i]
            qw = bl.attention.self.query.weight;  qb = bl.attention.self.query.bias
            kw = bl.attention.self.key.weight;    kb = bl.attention.self.key.bias
            vw = bl.attention.self.value.weight;  vb = bl.attention.self.value.bias
            with torch.no_grad():
                blk.self_attn.in_proj_weight.copy_(torch.cat([qw, kw, vw], dim=0))
                blk.self_attn.in_proj_bias.copy_(torch.cat([qb, kb, vb], dim=0))
                blk.self_attn.out_proj.weight.copy_(bl.attention.output.dense.weight)
                blk.self_attn.out_proj.bias.copy_(bl.attention.output.dense.bias)

                blk.ln1.weight.copy_(bl.attention.output.LayerNorm.weight)
                blk.ln1.bias.copy_(bl.attention.output.LayerNorm.bias)

                blk.ffn[0].weight.copy_(bl.intermediate.dense.weight)
                blk.ffn[0].bias.copy_(bl.intermediate.dense.bias)
                blk.ffn[2].weight.copy_(bl.output.dense.weight)
                blk.ffn[2].bias.copy_(bl.output.dense.bias)

                blk.ln2.weight.copy_(bl.output.LayerNorm.weight)
                blk.ln2.bias.copy_(bl.output.LayerNorm.bias)

        del bert
