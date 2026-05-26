from __future__ import annotations

import json
import os
from typing import Iterable

from utils.retriever import SearchResult


DISCLAIMER = "本回答仅供保险精算学习与知识管理参考，不构成保险销售、投资建议或精算正式意见。"


def generate_answer(question: str, results: Iterable[SearchResult]) -> tuple[str, str]:
    result_list = list(results)
    if not result_list:
        return f"未检索到足够相关的知识点。建议换一种问法，或在知识库中补充相关条目。\n\n{DISCLAIMER}", "本地模板"

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            return generate_openai_answer(question, result_list, api_key), "OpenAI API"
        except Exception as exc:
            local = generate_local_answer(question, result_list)
            return f"{local}\n\n注：OpenAI API 调用失败，已切换为本地模板。错误信息：{exc}", "本地模板"

    return generate_local_answer(question, result_list), "本地模板"


def generate_openai_answer(question: str, results: list[SearchResult], api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    evidence = [
        {
            "id": item.id,
            "category": item.category,
            "question": item.question,
            "answer": item.answer,
            "source": item.source,
            "keywords": item.keywords,
        }
        for item in results
    ]
    prompt = f"""
你是一个保险精算知识库 AI 助手。请只基于检索结果回答用户问题，不要编造检索结果之外的事实。

用户问题：{question}

检索结果 JSON：
{json.dumps(evidence, ensure_ascii=False)}

输出要求：
1. 先给出直接回答。
2. 再列出 2-4 个要点解释。
3. 必须写出引用来源，格式为「引用：来源名称 - 相关问题」。
4. 最后加入风险提示：{DISCLAIMER}
"""
    response = client.responses.create(
        model=model,
        input=prompt,
        max_output_tokens=900,
    )
    return response.output_text


def generate_local_answer(question: str, results: list[SearchResult]) -> str:
    top = results[0]
    bullets = "\n".join(
        f"- {item.answer}（来源：{item.source}；相关问题：{item.question}）"
        for item in results
    )
    sources = "\n".join(
        f"- {item.source} - {item.question}"
        for item in results
    )
    return f"""## 直接回答
关于「{question}」，知识库中最相关的解释是：{top.answer}

## 参考知识点
{bullets}

## 综合说明
从检索结果看，这个问题属于「{top.category}」范畴。理解时应关注关键词：{top.keywords}。如果用于实际产品定价、准备金评估或风险管理，还需要结合具体产品条款、精算假设、监管规则和公司经验数据。

## 引用来源
{sources}

## 风险提示
{DISCLAIMER}"""
