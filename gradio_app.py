"""Gradio 前端：本地 Qwen 对话 + 图片内容占比识别（语义分割）。

功能
----
1. 文本对话：调用本地 Qwen2.5-0.5B-Instruct（CPU，流式）
2. 图片识别：DeepLabV3 语义分割，统计各类内容像素占比，
   输出「分割叠加图」和「占比饼图」两张结果图

启动（项目根目录）:
    .\\.venv\\Scripts\\python.exe gradio_app.py

浏览器打开终端里打印的本地地址（默认 http://127.0.0.1:7860）。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

ROOT = Path(__file__).resolve().parent
MODELS_ROOT = ROOT / "models"

# Pascal VOC 21 类（DeepLabV3 COCO/VOC 预训练常用标签）
VOC_CLASSES = [
    "背景",
    "飞机",
    "自行车",
    "鸟",
    "船",
    "瓶子",
    "公交车",
    "汽车",
    "猫",
    "椅子",
    "牛",
    "餐桌",
    "狗",
    "马",
    "摩托车",
    "人",
    "盆栽",
    "羊",
    "沙发",
    "火车",
    "显示器",
]

_tokenizer: Any = None
_chat_model: Any = None
_seg_model: Any = None
_seg_preprocess: Any = None
_chat_lock = threading.Lock()


def find_qwen_dir() -> Path:
    candidates = [
        MODELS_ROOT / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master",
        MODELS_ROOT / "Qwen" / "Qwen2.5-0.5B-Instruct",
        MODELS_ROOT / "Qwen2.5-0.5B-Instruct",
    ]
    for p in candidates:
        if (p / "config.json").exists():
            return p
    for cfg in MODELS_ROOT.rglob("config.json"):
        parent = cfg.parent
        if any(parent.glob("*.safetensors")) or any(parent.glob("*.bin")):
            return parent
    raise FileNotFoundError("未找到 Qwen 模型，请先运行 download_qwen_modelscope.py")


def load_models() -> None:
    global _tokenizer, _chat_model, _seg_model, _seg_preprocess

    # 1) 对话模型
    qwen_dir = find_qwen_dir()
    print(f"[gradio] 加载对话模型: {qwen_dir}")
    _tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir), trust_remote_code=True)
    _chat_model = AutoModelForCausalLM.from_pretrained(
        str(qwen_dir),
        dtype=torch.float32,
        device_map=None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    _chat_model.to("cpu")
    _chat_model.eval()

    # 2) 分割模型（图片内容占比）
    print("[gradio] 加载 DeepLabV3 分割模型（首次会下载权重）...")
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    _seg_preprocess = weights.transforms()
    _seg_model = deeplabv3_resnet50(weights=weights)
    _seg_model.to("cpu")
    _seg_model.eval()
    print("[gradio] 模型就绪")


def chat_stream(message: str, history: list[dict[str, str]], system: str, max_new_tokens: int):
    """Gradio Chatbot 流式回复。"""
    if not message or not message.strip():
        yield history
        return
    if _chat_model is None:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "模型未加载完成"},
        ]
        yield history
        return

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ""},
    ]
    yield history

    messages = [{"role": "system", "content": system or "你是一个简洁的中文助手。"}]
    # 把历史用户/助手轮次带上（去掉刚加的空助手）
    for turn in history[:-1]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    text = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer([text], return_tensors="pt")
    inputs = {k: v.to("cpu") for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        _tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    gen_kwargs = {
        **inputs,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "streamer": streamer,
    }

    if not _chat_lock.acquire(blocking=False):
        history[-1]["content"] = "模型忙碌，请稍后再试"
        yield history
        return

    try:
        worker = threading.Thread(target=_chat_model.generate, kwargs=gen_kwargs, daemon=True)
        worker.start()
        buf = []
        for piece in streamer:
            buf.append(piece)
            history[-1]["content"] = "".join(buf)
            yield history
        worker.join()
        if not history[-1]["content"]:
            history[-1]["content"] = "(空回复)"
            yield history
    finally:
        _chat_lock.release()


def _color_palette(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    colors = rng.integers(40, 230, size=(n, 3), dtype=np.uint8)
    colors[0] = np.array([30, 30, 30], dtype=np.uint8)  # 背景偏暗
    return colors


def analyze_image(image: Image.Image | None, top_k: int = 8):
    """识别图片内容占比，返回：叠加分割图、饼图、文字说明。"""
    if image is None:
        return None, None, "请先上传图片"

    image = image.convert("RGB")
    # DeepLab 预处理要求固定接口：PIL -> tensor batch
    batch = _seg_preprocess(image)
    # weights.transforms() 在新版返回 tensor[C,H,W]
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)

    with torch.no_grad():
        out = _seg_model(batch)["out"]  # [1, C, h, w]
        # 上采样回原图尺寸
        out = F.interpolate(out, size=image.size[::-1], mode="bilinear", align_corners=False)
        pred = out.argmax(1)[0].cpu().numpy().astype(np.int32)

    h, w = pred.shape
    total = h * w
    unique, counts = np.unique(pred, return_counts=True)
    pairs = sorted(zip(unique.tolist(), counts.tolist(), strict=True), key=lambda x: -x[1])

    # 文字报告
    lines = [f"图片尺寸: {w} x {h}", "内容占比（按像素）:"]
    labels, ratios = [], []
    for cls_id, cnt in pairs[: int(top_k)]:
        name = VOC_CLASSES[cls_id] if 0 <= cls_id < len(VOC_CLASSES) else f"类别{cls_id}"
        ratio = cnt / total
        labels.append(name)
        ratios.append(ratio)
        lines.append(f"- {name}: {ratio:.2%}  ({cnt} 像素)")

    # 1) 分割叠加图
    palette = _color_palette(len(VOC_CLASSES))
    color_mask = palette[np.clip(pred, 0, len(VOC_CLASSES) - 1)]
    overlay = (0.45 * np.asarray(image, dtype=np.float32) + 0.55 * color_mask.astype(np.float32)).astype(
        np.uint8
    )
    overlay_img = Image.fromarray(overlay)

    # 2) 占比饼图（图片输出）
    fig, ax = plt.subplots(figsize=(6, 6))
    # 过滤占比过小的类，避免饼图太碎
    keep = [(lb, rt) for lb, rt in zip(labels, ratios, strict=True) if rt >= 0.01]
    if not keep:
        keep = list(zip(labels, ratios, strict=True))
    pie_labels = [f"{lb}\n{rt:.1%}" for lb, rt in keep]
    pie_vals = [rt for _, rt in keep]
    ax.pie(pie_vals, labels=pie_labels, startangle=90, counterclock=False)
    ax.set_title("图片内容占比")
    fig.tight_layout()
    from io import BytesIO

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    pie_img = Image.open(buf).convert("RGB")

    return overlay_img, pie_img, "\n".join(lines)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="本地 Qwen + 图片占比识别") as demo:
        gr.Markdown(
            """
            # 本地 AI 工作台（Gradio）
            - **对话**：本地 Qwen2.5-0.5B（CPU 流式）
            - **图片识别**：DeepLabV3 语义分割，统计内容占比，并以**图片**输出结果
            """
        )
        with gr.Tab("文本对话"):
            chatbot = gr.Chatbot(height=420, label="Qwen 对话")
            system = gr.Textbox(value="你是一个简洁的中文助手。", label="系统提示")
            max_tokens = gr.Slider(32, 512, value=128, step=16, label="max_new_tokens")
            msg = gr.Textbox(label="输入问题", placeholder="例如：什么是机器学习？", lines=2)
            with gr.Row():
                send = gr.Button("发送", variant="primary")
                clear = gr.Button("清空")

            send.click(chat_stream, inputs=[msg, chatbot, system, max_tokens], outputs=chatbot).then(
                lambda: "", None, msg
            )
            msg.submit(chat_stream, inputs=[msg, chatbot, system, max_tokens], outputs=chatbot).then(
                lambda: "", None, msg
            )
            clear.click(lambda: [], None, chatbot)

        with gr.Tab("图片内容占比识别"):
            gr.Markdown("上传图片后，识别主要物体/区域，并输出**分割叠加图**和**占比饼图**。")
            with gr.Row():
                inp = gr.Image(type="pil", label="上传图片")
                with gr.Column():
                    out_overlay = gr.Image(type="pil", label="分割叠加图（图片输出）")
                    out_pie = gr.Image(type="pil", label="内容占比饼图（图片输出）")
            top_k = gr.Slider(3, 15, value=8, step=1, label="展示前 N 类")
            report = gr.Textbox(label="占比明细", lines=12)
            run = gr.Button("开始识别", variant="primary")
            run.click(analyze_image, inputs=[inp, top_k], outputs=[out_overlay, out_pie, report])

    return demo


def main() -> None:
    load_models()
    demo = build_ui()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
