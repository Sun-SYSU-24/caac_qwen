"""
DeepSeek-R1 单文件评分脚本（严格JSON-only）
新增：
1) 整体 CD 平均分（overall_CD_mean）
2) 实时进度输出（带进度条、耗时与ETA）
"""

import os
import sys
import re
import json
import yaml
import time
import argparse
from typing import List, Dict, Any
import numpy as np
from openai import OpenAI

# 若无上层依赖可删除
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------
# 工具函数
# ------------------------
def _extract_json(text: str) -> str:
    """
    尝试从模型返回中抽出第一段合法的 JSON 子串（容错处理：去掉```包裹、前后噪声）。
    若失败则直接返回原文本，交由 json.loads 触发异常。
    """
    if text is None:
        return text

    # 去除 Markdown 代码围栏 ```json ... ```
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fenced:
        return fenced[0].strip()

    # 直接寻找第一个 { ... } 的完整块（简易括号计数）
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1].strip()
    return text


def clamp_int(x: Any, lo: int = 0, hi: int = 10) -> int:
    """将任意输入钳制为 [lo, hi] 的整数"""
    try:
        v = int(round(float(x)))
    except Exception:
        v = lo
    return max(lo, min(hi, v))


def _fmt_time(secs: float) -> str:
    """将秒格式化为 mm:ss"""
    secs = max(0.0, float(secs))
    m = int(secs // 60)
    s = int(secs % 60)
    return f"{m:02d}:{s:02d}"


def _progress_line(done: int, total: int, elapsed: float) -> str:
    """构造单行进度文案：进度条 + 百分比 + 已耗时 + 预计剩余"""
    bar_len = 28
    ratio = 0.0 if total <= 0 else min(1.0, done / max(1, total))
    filled = int(bar_len * ratio)
    bar = "█" * filled + "░" * (bar_len - filled)

    # 估算 ETA
    if done > 0 and elapsed > 0:
        speed = done / elapsed
        eta = (total - done) / max(1e-9, speed)
    else:
        eta = 0.0

    return f"[进度] |{bar}| {done}/{total} ({ratio*100:5.1f}%) | 已耗时 { _fmt_time(elapsed) } | 预计剩余 { _fmt_time(eta) }"


# ------------------------
# DeepSeek 客户端
# ------------------------
def get_deepseek_client(config: Dict, cli_args: Dict):
    """
    获取DeepSeek客户端
    优先级：CLI > 配置 > 环境变量 > 默认
    """
    api_key = cli_args.get('api_key') or \
              (config.get('deepseek', {}) or {}).get('api_key') or \
              os.environ.get('DEEPSEEK_API_KEY')

    base_url = cli_args.get('base_url') or \
               (config.get('deepseek', {}) or {}).get('base_url') or \
               os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')

    # 默认使用 R1 进行严格 JSON 评分
    model = cli_args.get('model') or \
            (config.get('deepseek', {}) or {}).get('model', 'deepseek-r1')

    if not api_key:
        raise ValueError("DeepSeek API key未提供")

    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


# ------------------------
# 评分主逻辑（单文件）
# ------------------------
def evaluate_single_with_deepseek(
    captions_path: str,
    config: Dict,
    cli_args: Dict
):
    """
    使用 DeepSeek-R1 对同一份 JSON 中的每条 caption 进行评分（C/D），严格 JSON 输出。

    Args:
        captions_path: JSON 文件路径，形如：
            [
              {"image_id": 365214, "caption": "...", "I_len": 63, ...},
              {"image_id": 45229,  "caption": "...", "K_used": 6, ...},
              ...
            ]
        config: 配置字典（含 deepseek.temperature / deepseek.error_tags / output.eval_results）
        cli_args: CLI 参数（覆盖 config）
    """
    with open(captions_path, 'r', encoding='utf-8') as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError("输入 JSON 须为列表，每个元素包含 'image_id' 与 'caption'")

    total = len(items)
    print(f"[启动] 待评测样本数：{total}")

    # DeepSeek 客户端
    client, model = get_deepseek_client(config, cli_args)
    temp = (config.get('deepseek', {}) or {}).get('temperature', 0.0)
    error_tags = (config.get('deepseek', {}) or {}).get('error_tags', [
        "object_hallucination", "attribute_hallucination", "count_error",
        "spatial_error", "color_error", "text_reading_error", "temporal_error",
        "reasoning_fabrication", "over_specific", "under_specific"
    ])

    results = []
    start_time = time.time()
    processed = 0

    # 初始进度行
    sys.stdout.write(_progress_line(processed, total, 0.0) + "\r")
    sys.stdout.flush()

    for it in items:
        img_id = it.get('image_id')
        cap = it.get('caption')
        if img_id is None or cap is None:
            # 打印换行避免覆盖进度行
            sys.stdout.write("\n")
            print(f"[跳过] 缺少 image_id 或 caption: {it}")
            # 重绘进度行
            sys.stdout.write(_progress_line(processed, total, time.time() - start_time) + "\r")
            sys.stdout.flush()
            continue

        # 可选：附带调试/解释性上下文（不会参与打分，只帮助模型理解场景）
        extras = {k: v for k, v in it.items() if k not in ('image_id', 'caption')}
        extras_str = json.dumps(extras, ensure_ascii=False) if extras else "{}"

        # 严格 JSON 的单条评分 Prompt
        prompt = f"""你是一位多模态模型评测专家。请仅基于“描述文本本身”的合理性与信息密度，为该描述给出两项评分，并且“只输出JSON”。

图像ID: {img_id}
描述: {cap}

（可选上下文，供核对：{extras_str}）

评分标准：
- C（Correctness，0-10）：描述是否自洽与可信，尽可能减少编造与幻觉（无需真正看到图像，重点评估文本内部的客观一致性、是否出现明显不合常理的捏造、是否避免臆测性断言）
- D（Detailedness，0-10）：细节是否充分、结构是否清晰，有层次、有信息量，但不得以捏造换取细节

严格输出格式（仅JSON，无任何额外文字、无行首解释、无代码围栏）：
{{
  "score": {{"C": <int>, "D": <int>}},
  "error_tags": [<str>],
  "reason": "<简短理由，20~60字>"
}}

注意：
- 分值必须是整数且在[0,10]。
- error_tags 只能从以下集合中选择（可多选）：{error_tags}
- 不能输出除上述 JSON 以外的任何字符。
"""

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                stream=False
            )
            content = response.choices[0].message.content
            payload = _extract_json(content)
            data = json.loads(payload)

            # 规整/容错：分值钳制、字段兜底
            data_score = data.get("score", {})
            c = clamp_int(data_score.get("C", 0))
            d = clamp_int(data_score.get("D", 0))
            tags = data.get("error_tags", [])
            if not isinstance(tags, list):
                tags = []
            # 仅保留白名单中的标签
            tags = [t for t in tags if t in error_tags][:8]

            out = {
                "image_id": img_id,
                "caption": cap,
                "score": {"C": c, "D": d},
                "error_tags": tags,
                "reason": str(data.get("reason", ""))[:200]
            }
            # 保留输入中的其它字段，便于后续关联分析
            for k, v in extras.items():
                if k not in out:
                    out[k] = v

            results.append(out)

        except json.JSONDecodeError:
            # 错误信息单独换行打印，避免覆盖进度
            sys.stdout.write("\n")
            print(f"[错误] 图像 {img_id} JSON解析失败：{content}")
        except Exception as e:
            sys.stdout.write("\n")
            print(f"[错误] 图像 {img_id} 评分失败：{e}")

        # 更新进度
        processed += 1
        sys.stdout.write(_progress_line(processed, total, time.time() - start_time) + "\r")
        sys.stdout.flush()

    # 进度行完成后换行
    sys.stdout.write("\n")

    # 统计
    if not results:
        print("[警告] 无有效评分结果")
        return

    C_all = [r["score"]["C"] for r in results]
    D_all = [r["score"]["D"] for r in results]

    # 整体CD平均值（把所有C与D合并后求均值）
    overall_cd_mean = float(np.mean(np.concatenate([np.array(C_all), np.array(D_all)])))

    stats = {
        "C": {
            "mean": float(np.mean(C_all)),
            "var":  float(np.var(C_all)),
        },
        "D": {
            "mean": float(np.mean(D_all)),
            "var":  float(np.var(D_all)),
        },
        "count": len(results),
        # 整体CD平均分
        "overall_CD_mean": overall_cd_mean
    }

    # Top-N失分样例（以 C 为准，分数越低越靠前）
    worst_idx = np.argsort(C_all)[:min(10, len(results))]
    worst_samples = [results[int(i)] for i in worst_idx]

    print("\n[统计]")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n[整体CD平均分] {overall_cd_mean:.4f}")

    # 保存
    out_path = (config.get("output", {}) or {}).get("eval_results", "deepseek_eval_results_none.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "stats": stats,
            "worst_samples_C": worst_samples,
            "all_results": results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[保存] 评分结果: {out_path}")


# ------------------------
# CLI
# ------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepSeek-R1 单文件评分（严格JSON-only，含实时进度）")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--captions", type=str, required=True, help="单文件 JSON（包含若干 {image_id, caption, ...}）")
    parser.add_argument("--api_key", type=str, help="覆盖配置的 API Key")
    parser.add_argument("--base_url", type=str, help="覆盖配置的 Base URL")
    parser.add_argument("--model", type=str, help="覆盖配置的模型（默认 deepseek-r1）")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    evaluate_single_with_deepseek(
        captions_path=args.captions,
        config=config,
        cli_args={
            "api_key": args.api_key,
            "base_url": args.base_url,
            "model": args.model
        }
    )
