"""从魔搭 ModelScope 下载 Qwen2.5-0.5B-Instruct（约 1GB，适合 CPU 推理实战）。"""

from __future__ import annotations

from pathlib import Path

from modelscope.hub.snapshot_download import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "models"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"目标模型: {MODEL_ID}")
    print(f"缓存目录: {CACHE_DIR}")
    print("开始下载（约 1GB，请保持网络畅通）...")

    # 与截图一致：snapshot_download + cache_dir
    model_dir = snapshot_download(
        MODEL_ID,
        cache_dir=str(CACHE_DIR),
        revision="master",
    )
    print(f"模型已下载至: {model_dir}")


if __name__ == "__main__":
    main()
