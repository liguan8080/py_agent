# .docx 不是纯文本；要按「正文里出现的顺序」同时遍历段落和表格
# 单块/单行失败只记日志，继续读后面内容
# 任务入口使用异步：asyncio.run -> async main
import asyncio
import json
import logging

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

path = r"C:\Users\Administrator\Desktop\基于Spring_AI_Alibaba的企业级多智能体系统技术方案(1).docx"


def iter_block_items(doc):
    """按文档顺序依次产出段落、表格。"""
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def read_paragraph(paragraph, index):
    text = paragraph.text
    if text.strip():
        print(text)


def read_table(table, index):
    print("--- 表格 ---")
    for row_idx, row in enumerate(table.rows, start=1):
        cells = []
        try:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                print(" | ".join(cells))
        except Exception:
            logger.exception("第 %s 个表格第 %s 行读取失败，已跳过", index, row_idx)
        finally:
            with open("data.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "index": index,
                        "row_idx": row_idx,
                        "cells": cells,
                    },
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
    print("------------")


def read_document_sync(file_path: str) -> None:
    """同步读取逻辑（python-docx 本身是阻塞的）。"""
    try:
        doc = Document(file_path)
    except Exception:
        logger.exception("打开文档失败: %s", file_path)
        raise

    for i, block in enumerate(iter_block_items(doc), start=1):
        try:
            if isinstance(block, Paragraph):
                read_paragraph(block, i)
            elif isinstance(block, Table):
                read_table(block, i)
        except Exception:
            logger.exception("第 %s 块内容读取失败，已跳过", i)

    logger.info("文档读取结束")


async def main() -> None:
    """异步任务入口。"""
    logger.info("异步任务开始")
    # python-docx 是同步库，放到线程池，避免卡住事件循环
    await asyncio.to_thread(read_document_sync, path)
    logger.info("异步任务结束")


if __name__ == "__main__":
    asyncio.run(main())
