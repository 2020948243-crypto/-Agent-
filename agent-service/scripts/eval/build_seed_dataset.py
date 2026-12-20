"""从本地条款 PDF 生成 RAG 评测集种子数据（JSONL）。

用法（在 agent-service 目录下）：
    python scripts/eval/build_seed_dataset.py
    python scripts/eval/build_seed_dataset.py --kb-dir data/raw/kb --out data/eval/qa_seed.jsonl

每个产品生成 6 道题（4 单条款 / 1 跨条款 / 1 无答案），共 60 道。
生成后会自动校验 expected_sections / answer_keywords 是否能在原文里找到；
校验不通过的条目会被丢弃并打印原因。生成结果是草稿，建议人工抽查后再用于对比实验。
"""
import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path

from langchain.chat_models import init_chat_model
from pypdf import PdfReader

# pypdf 解析部分 PDF 字体会刷大量 warning，不影响文本抽取，压掉
logging.getLogger("pypdf").setLevel(logging.ERROR)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings  # noqa: E402

PROMPT_TEMPLATE = """你是保险条款评测集编写助手。下面是一份保险条款全文（PDF 抽取文本，可能含表格排版噪声）。
请围绕这份条款编写 {n} 道评测题，严格输出 JSON 数组，不要输出任何解释或代码围栏。

题目配比：
- 4 道 single_clause：单条款查询，答案在一个小节内能找到；
- 1 道 cross_clause：跨条款/跨小节问题，需要两个或以上小节的信息才能完整回答；
- 1 道 no_answer：条款没有给出答案的合理用户问题（如理赔率、客服电话、实际分红收益、某医院能否直付等）。

每道题的字段：
- type: "single_clause" | "cross_clause" | "no_answer"
- question: 用户口吻的自然中文问题，15~40 字；不要出现"根据第X条"之类的提示；不要出现其他产品名
- expected_sections: 数组，能回答该题的小节标题关键词（如 ["犹豫期"]），尽量用条款中的小节名，不要带编号；no_answer 填 []
- answer_keywords: 数组，答案中必须出现的 2~4 个关键词或数值（如 ["15日"]），必须能在原文中原样找到；no_answer 填 []
- answerable: true 或 false（no_answer 为 false）
- reason: 仅 no_answer 需要，说明为什么条款回答不了

输出示例：
[
  {{"type": "single_clause", "question": "这款产品的犹豫期是多少天？", "expected_sections": ["犹豫期"], "answer_keywords": ["15日"], "answerable": true}},
  {{"type": "no_answer", "question": "这款产品去年的理赔率是多少？", "expected_sections": [], "answer_keywords": [], "answerable": false, "reason": "条款只约定保障责任，不含理赔率数据"}}
]

条款全文：
{text}
"""


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def normalize(text: str) -> str:
    """去掉全部空白，避免 PDF 抽取时数字与单位之间多空格导致误判"""
    return re.sub(r"\s+", "", text or "")


def content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def parse_json_array(text: str) -> list[dict]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("模型输出中找不到 JSON 数组")
    return json.loads(cleaned[start : end + 1])


def validate_item(item: dict, norm_text: str) -> tuple[bool, str]:
    """检查题目字段，并把模型编造的分节/关键词挡掉"""

    if item.get("type") not in ("single_clause", "cross_clause", "no_answer"):
        return False, "type 非法"
    if not isinstance(item.get("question"), str) or len(item["question"].strip()) < 8:
        return False, "question 过短"
    if item.get("type") == "no_answer":
        if item.get("answerable") is not False:
            item["answerable"] = False
        item["expected_sections"] = []
        item["answer_keywords"] = []
        return True, ""

    sections = item.get("expected_sections") or []
    keywords = item.get("answer_keywords") or []
    if not sections or not keywords:
        return False, "缺少 expected_sections 或 answer_keywords"

    for section in sections:
        token = normalize(str(section))
        if not token or token not in norm_text:
            return False, f"分节 {section!r} 在原文中不存在"
    for keyword in keywords:
        token = normalize(str(keyword))
        if not token or token not in norm_text:
            return False, f"关键词 {keyword!r} 在原文中不存在"

    if item.get("type") == "cross_clause" and len(sections) < 2:
        return False, "cross_clause 至少需要两个 section"

    item["answerable"] = True
    return True, ""


async def generate_for_pdf(model, pdf_path: Path, questions_per_product: int) -> list[dict]:
    text = extract_pdf_text(pdf_path)
    prompt = PROMPT_TEMPLATE.format(n=questions_per_product, text=text)
    response = await model.ainvoke(prompt)
    raw_text = content_to_text(response.content)
    items = parse_json_array(raw_text)

    norm_text = normalize(text)
    valid: list[dict] = []
    for item in items:
        ok, reason = validate_item(item, norm_text)
        if ok:
            valid.append(item)
        else:
            print(f"  [丢弃] {pdf_path.name}: {reason} -> {item.get('question')}")
    return valid


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb-dir", default=str(PROJECT_ROOT / "data" / "raw" / "kb"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "eval" / "qa_seed.jsonl"))
    parser.add_argument("--questions-per-product", type=int, default=6)
    args = parser.parse_args()

    kb_dir = Path(args.kb_dir)
    pdfs = sorted(kb_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"未找到条款 PDF：{kb_dir}")

    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for i, pdf in enumerate(pdfs, start=1):
        print(f"[{i}/{len(pdfs)}] 处理 {pdf.name}")
        try:
            items = await generate_for_pdf(model, pdf, args.questions_per_product)
        except Exception as exc:  # 单个产品失败不影响其它产品
            print(f"  [失败] {pdf.name}: {type(exc).__name__}: {exc}")
            continue
        for item in items:
            records.append(
                {
                    "id": f"Q{len(records) + 1:03d}",
                    "clause_name": pdf.name,
                    "type": item["type"],
                    "question": item["question"].strip(),
                    "answerable": bool(item.get("answerable", True)),
                    "expected_sections": item.get("expected_sections", []),
                    "answer_keywords": item.get("answer_keywords", []),
                    "reason": item.get("reason", ""),
                    "source": "pdf_auto",
                }
            )

    with out_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for record in records:
        counts[record["type"]] = counts.get(record["type"], 0) + 1
    print(f"\n完成：共 {len(records)} 道题 -> {out_path}")
    print(f"分布：{counts}")


if __name__ == "__main__":
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    asyncio.run(main(), loop_factory=loop_factory)
