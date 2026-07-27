"""Transformers CPU 推理实战：加载魔搭下载的 Qwen2.5-0.5B-Instruct。

流程：
1. 先运行 download_qwen_modelscope.py 下载模型
2. 再运行本脚本做 CPU 对话推理

注意：
- 强制使用 CPU（device_map=None + .to('cpu')）
- 0.5B 小模型可在 CPU 上跑；首 token 可能较慢，属正常
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = ROOT / "models"


def find_model_dir() -> Path:
    """定位 snapshot_download 落下的模型目录。"""
    # ModelScope 常见路径（不同版本布局略有差异）
    candidates = [
        MODELS_ROOT / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master",
        MODELS_ROOT / "Qwen" / "Qwen2.5-0.5B-Instruct",
        MODELS_ROOT / "Qwen2.5-0.5B-Instruct",
    ]
    for p in candidates:
        if (p / "config.json").exists():
            return p

    # 兜底：在 models 下递归找含权重的目录
    for cfg in MODELS_ROOT.rglob("config.json"):
        parent = cfg.parent
        if any(parent.glob("*.safetensors")) or any(parent.glob("*.bin")):
            return parent

    raise FileNotFoundError(
        f"未找到模型，请先运行: python src/py_agent/download_qwen_modelscope.py\n"
        f"期望目录: {candidates[0]}"
    )


def main() -> None:
    model_dir = find_model_dir()
    print(f"加载模型: {model_dir}")
    print(f"PyTorch: {torch.__version__}, CUDA可用: {torch.cuda.is_available()} (本脚本强制 CPU)")

    # CPU 推理：不要用 device_map='cuda' / 'auto' 占 GPU
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float32,  # CPU 用 float32 更稳妥
        device_map=None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()

    messages = [
        {"role": "system", "content": "你是一个简洁的中文助手。"},
        {"role": "user", "content": "2岁小男孩不听话，爱哭闹怎么办？"},
    ]

    # Qwen 对话模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt")
    # 全部放到 CPU
    inputs = {k: v.to("cpu") for k, v in inputs.items()}

    print("\n开始生成（CPU，可能需要几十秒）...\n")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    # 只解码新生成部分
    generated = output_ids[0][inputs["input_ids"].shape[-1] :]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    print("=== 模型回答 ===")
    print(answer)


if __name__ == "__main__":
    main()
