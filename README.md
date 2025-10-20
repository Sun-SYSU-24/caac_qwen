# Qwen2.5-VL 幻觉缓解框架

基于Q-Former、AAR、CDAR的多模态幻觉缓解方案。

## 快速开始

### 1. 环境安装
```bash
pip install -r requirements.txt
```

### 2. 训练Q-Former
```bash
python runners/train_qformer.py --config configs/default.yaml
```

**可选CLI覆盖：**
```bash
python runners/train_qformer.py \
    --config configs/default.yaml \
    --epochs 20 \
    --lr 5e-5 \
    --batch_size 32
```

### 3. 推理（带AAR+CDAR）
```bash
python runners/infer_caption.py \
    --config configs/default.yaml \
    --max_new_tokens 512 \
    --qformer_ckpt checkpoints/qformer_latest.pth
```

### 4. 导出注意力统计
```bash
python runners/dump_attn.py \
    --attn_stats attn_stats.pth \
    --output_dir viz_out
```

### 5. 评测（DeepSeek）
```bash
python eval/deepseek_score.py \
    --config configs/default.yaml \
    --captions_a captions_output.json \
    --captions_b baseline_captions.json \
    --api_key YOUR_DEEPSEEK_KEY \
    --base_url https://api.deepseek.com \
    --model deepseek-r1
```

### 6. 消融实验
```bash
python eval/ablation.py --config configs/default.yaml
```

### 7. 可视化
```bash
# Top-K overlay (heatmap模式)
python viz/overlay_topk.py \
    --image path/to/image.jpg \
    --mode heatmap \
    --output topk_heatmap.png

# Top-K overlay (boxes模式)
python viz/overlay_topk.py \
    --image path/to/image.jpg \
    --mode boxes \
    --output topk_boxes.png

# V vs V_u曲线
python viz/plot_attn.py --dir viz_out
```

---

## 层插拔配置

在`configs/default.yaml`中修改：
```yaml
aar:
  enabled: true
  layers: [0,1,2,3,4,5,6,7,8,9]  # 前10层应用AAR
  
cdar:
  enabled: true
  layers: [0,1,2,3,4,5,6,7,8,9]  # 前10层应用CDAR
```

**默认层配理由：**
- **AAR前10层**：早期层对视觉特征敏感，注意力缩放效果明显
- **CDAR前10层**：早期层位置偏置严重，内容驱动去偏效果最佳

---

## 配置优先级

所有配置遵循：**CLI > 配置文件 > 环境变量 > 默认值**

### max_new_tokens覆盖示例
```bash
# 方式1：CLI（最高优先级）
python runners/infer_caption.py --max_new_tokens 1024

# 方式2：配置文件
# 在configs/default.yaml中修改generation.max_new_tokens

# 方式3：默认值（代码中默认512）
```

### DeepSeek API配置优先级
```bash
# 方式1：CLI（最高优先级）
python eval/deepseek_score.py --api_key XXX --base_url YYY --model ZZZ

# 方式2：配置文件
# 在configs/default.yaml的deepseek部分配置

# 方式3：环境变量
export DEEPSEEK_API_KEY="your_key"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"

# 方式4：默认值
# base_url="https://api.deepseek.com", model="deepseek-r1"
```

---

## 关键实现细节

### 1. 切片索引规则

图像tokens在序列最前：
```python
I_len = n_image_tokens
Q_start = I_len  # 查询起始位置
cross_attn = attn[..., Q_start:, :I_len]  # 查询→图像
```

### 2. AAR触发条件

**仅使用V**（第一次前向），不与V_u比较：
```python
trigger = (V中Top-K patch均值) < (V中全部patch均值)
```

### 3. AAR缩放
```python
λ_t = λ_min * p_t + λ_max * (1 - p_t)
# p_t：当前步最大预测概率（逐步更新）
```

### 4. PRL损失

Top-K自举（无标注）：
- **正样本**：Top-K patch
- **负样本**：从非Top-K中采样（支持hard negative）

---

## 可能的坑点

1. **CUDA内存**：Qwen2.5-VL-7B需要至少16GB显存
2. **RoPE适配**：CDAR需要修改position_ids，当前为简化实现
3. **注意力维度**：确保Q/K维度对齐，注意`[B,H,Q,I]`与`[B,L,H,Q,I]`

---

## 日志期望

首轮推理会打印：
```
[形状检查]
[形状] f_i: [1, 256, 768]
[形状] topk_indices: [1, 8]
I_len=256, K=8
[形状] V: [1, 32, 8, 50, 256]
[形状] V_u: [1, 32, 8, 50, 8]
[AAR] 触发率: 45.31%
  Layer 0: 50.00%
  Layer 1: 62.50%
  ...
```

---

## 单元测试

运行简单测试（TODO：需补充test/目录）：
```bash
python -m pytest tests/ -v
```

---

## 引用

如果本项目对您有帮助，请引用相关论文：
- CAAC: [arXiv:2505.21472](https://arxiv.org/abs/2505.21472)
- IMCCD: [arXiv:2501.01926](https://arxiv.org/abs/2501.01926)
- BLIP-2: [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)