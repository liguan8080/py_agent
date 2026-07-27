"""FastAPI 封装本地 Qwen2.5-0.5B（CPU）推理服务 —— 支持流式输出。

启动（在项目根目录）:
    .\\.venv\\Scripts\\uvicorn.exe main:app --reload --port 8000

浏览器试用:
    http://127.0.0.1:8000/          简易聊天页（流式）
    http://127.0.0.1:8000/docs      Swagger 调试
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parent
MODELS_ROOT = ROOT / "models"

_tokenizer: Any = None
_model: Any = None
_lock = threading.Lock()


def find_model_dir() -> Path:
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
    raise FileNotFoundError("未找到本地模型，请先运行 download_qwen_modelscope.py")


def load_model() -> None:
    global _tokenizer, _model
    model_dir = find_model_dir()
    print(f"[startup] 加载模型: {model_dir}")
    _tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    _model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float32,
        device_map=None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    _model.to("cpu")
    _model.eval()
    print("[startup] 模型已加载到 CPU，服务就绪")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="本地 Qwen CPU 推理 API",
    description="封装 ModelScope 下载的 Qwen2.5-0.5B-Instruct（支持 SSE 流式输出）",
    version="0.2.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str = Field(..., examples=["用一句话介绍 FastAPI"])
    system: str = Field(default="你是一个简洁的中文助手。")
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    reply: str
    model: str = "Qwen2.5-0.5B-Instruct"
    device: str = "cpu"


def _build_inputs(req: ChatRequest) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": req.system},
        {"role": "user", "content": req.message},
    ]
    text = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer([text], return_tensors="pt")
    return {k: v.to("cpu") for k, v in inputs.items()}


def _stream_generate(req: ChatRequest) -> Iterator[str]:
    """SSE：逐 token/片段推送 data: {"delta": "..."}，结束发 data: [DONE]。"""
    if not _lock.acquire(blocking=False):
        yield f"data: {json.dumps({'error': '模型忙碌，请稍后再试'}, ensure_ascii=False)}\n\n"
        return

    try:
        inputs = _build_inputs(req)
        streamer = TextIteratorStreamer(
            _tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs = {
            **inputs,
            "max_new_tokens": req.max_new_tokens,
            "do_sample": req.temperature > 0,
            "temperature": max(req.temperature, 1e-5),
            "top_p": 0.9,
            "streamer": streamer,
        }

        # generate 阻塞在子线程，主线程从 streamer 取增量文本
        worker = threading.Thread(target=_model.generate, kwargs=gen_kwargs, daemon=True)
        worker.start()

        for piece in streamer:
            if not piece:
                continue
            payload = {"delta": piece}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        worker.join()
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
    finally:
        _lock.release()


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """浏览器打开即可试用的简易页面（流式）。"""
    return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>本地 Qwen API 试用（流式）</title>
  <style>
    body { font-family: sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; }
    textarea, button { width: 100%; box-sizing: border-box; margin: 8px 0; padding: 10px; }
    button { cursor: pointer; background: #2563eb; color: #fff; border: 0; border-radius: 6px; }
    button:disabled { background: #93c5fd; cursor: not-allowed; }
    #out { white-space: pre-wrap; background: #f3f4f6; padding: 12px; border-radius: 6px; min-height: 80px; }
    a { color: #2563eb; }
  </style>
</head>
<body>
  <h1>本地 Qwen CPU 推理（流式）</h1>
  <p>也可打开 <a href="/docs" target="_blank">/docs</a> 调试。流式接口：<code>POST /chat/stream</code></p>
  <label>问题</label>
  <textarea id="msg" rows="4">用三句话介绍什么是机器学习。</textarea>
  <button id="btn" onclick="ask()">发送（流式输出）</button>
  <h3>回答</h3>
  <div id="out">等待提问...</div>
  <script>
    async function ask() {
      const out = document.getElementById('out');
      const btn = document.getElementById('btn');
      out.textContent = '';
      btn.disabled = true;
      try {
        const res = await fetch('/chat/stream', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ message: document.getElementById('msg').value })
        });
        if (!res.ok) throw new Error(await res.text());

        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\\n\\n');
          buffer = parts.pop();
          for (const part of parts) {
            const line = part.trim();
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (data === '[DONE]') continue;
            try {
              const obj = JSON.parse(data);
              if (obj.error) { out.textContent += '\\n[错误] ' + obj.error; }
              if (obj.delta) { out.textContent += obj.delta; }
            } catch (_) {}
          }
        }
        if (!out.textContent) out.textContent = '(空回复)';
      } catch (e) {
        out.textContent = '调用失败: ' + e;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_loaded": str(_model is not None)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """非流式：等全部生成完再返回（兼容旧调用）。"""
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="模型尚未加载完成")

    pieces: list[str] = []
    for event in _stream_generate(req):
        line = event.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if "error" in obj:
            raise HTTPException(status_code=503, detail=obj["error"])
        if "delta" in obj:
            pieces.append(obj["delta"])
    return ChatResponse(reply="".join(pieces))


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE 流式输出：浏览器/客户端可边收边显示。"""
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="模型尚未加载完成")

    return StreamingResponse(
        _stream_generate(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
