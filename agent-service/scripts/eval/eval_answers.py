"""回答层评测：检索 top-k → 大模型带引用作答 → 计算引用与拒答指标。

用法（在 agent-service 目录下，确保 PostgreSQL / Milvus / Ollama / DeepSeek 可用）：
    python scripts/eval/eval_answers.py
    python scripts/eval/eval_answers.py --config hybrid_rerank --k 5 --output data/eval/answer_eval.json

指标说明：
- 引用正确率：答案中被引用的来源里，属于“期望依据”的比例（按题平均；未引用记 0）；
- 引用命中率：至少引用了一个期望依据来源的题目占比；
- 答案关键词覆盖率 / 全命中率：answer_keywords 出现在答案中的比例；
- 无答案拒答正确率：no_answer 题中，回答明确表示条款未提及/无法确认的比例（规则匹配）；
- 端到端延迟 P50/P95：检索 + 拼资料 + 模型作答总耗时；拆出检索 / LLM 两段耗时。
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
for path in (str(EVAL_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.core.config import settings  # noqa: E402
from eval_retrieval import (  # noqa: E402
    build_vector_store,
    fetch_parent_rows,
    parent_matches_unit,
    retrieve,
)

SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。请仅根据下面提供的保险条款片段回答用户问题。
- 回答中的每个事实陈述必须紧跟 [ref-xxx] 引用标记，例如：等待期为180天[ref-001]。
- 只能使用给定资料，不要编造资料中没有的信息。
- 如果给定资料不足以回答，请直接说明“条款中未提及”或“无法确认”，不要猜测。
- 回答简短、准确。
""".strip()

REFUSAL_PATTERNS = [
    r"未提及",
    r"未包含",
    r"未找到",
    r"没有找到",
    r"无法确认",
    r"无法判断",
    r"无法回答",
    r"无法确定",
    r"资料不足",
    r"未约定",
    r"未载明",
    r"未涉及",
    r"条款中没有",
    r"条款中未",
    r"没有相关",
    r"没有提供",
    r"无法从.{0,12}(条款|资料|内容|材料)",
    r"无法为您",
    r"不能确定",
]
REFUSAL_REGEXES = [re.compile(pattern) for pattern in REFUSAL_PATTERNS]
CITATION_REGEX = re.compile(r"[\[【]\s*(ref-\d{3})\s*[\]】]", re.IGNORECASE)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def percentile(values: list[float], p: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[index]


def is_refusal(answer: str) -> bool:
    return any(regex.search(answer or "") for regex in REFUSAL_REGEXES)


def extract_citations(answer: str) -> list[str]:
    seen: list[str] = []
    for match in CITATION_REGEX.findall(answer or ""):
        ref = match.lower()
        if ref not in seen:
            seen.append(ref)
    return seen


def build_context(
    product_name: str,
    clause_name: str,
    question: str,
    refs: list[tuple[str, dict]],
    max_source_chars: int,
) -> str:
    parts = [
        f"当前咨询产品：{product_name}（条款：{clause_name}）",
        f"用户问题：{question}",
        "",
        "可参考资料：",
    ]
    for ref_id, parent in refs:
        section_path = " / ".join(parent.get("section_path") or [])
        content = (parent.get("content") or "")[:max_source_chars]
        parts.append(f"[{ref_id}] 小节：{section_path}\n{content}\n")
    if not refs:
        parts.append("（无可用资料）")
    return "\n".join(parts)


def gold_ref_ids(
    item: dict,
    refs: list[tuple[str, dict]],
) -> set[str]:
    """找出 top-k 来源里哪些是“期望依据”来源"""
    expected_parent_ids = {str(x) for x in item.get("expected_parent_ids") or []}
    sections = [str(s) for s in item.get("expected_sections") or [] if normalize(str(s))]
    keywords = [str(k) for k in item.get("answer_keywords") or [] if normalize(str(k))]

    gold: set[str] = set()
    for ref_id, parent in refs:
        parent_id = str(parent.get("id") or "")
        if expected_parent_ids:
            if parent_id in expected_parent_ids:
                gold.add(ref_id)
            continue
        if sections:
            if any(parent_matches_unit(parent, section, []) for section in sections):
                gold.add(ref_id)
        elif keywords and parent_matches_unit(parent, "", keywords):
            gold.add(ref_id)
    return gold


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "eval" / "qa_seed.jsonl"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "eval" / "answer_eval.json"))
    parser.add_argument("--config", default="hybrid_rerank", choices=("dense_only", "hybrid_rrf", "hybrid_rerank"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--fetch-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题（快速冒烟用，0=全部）")
    parser.add_argument("--max-source-chars", type=int, default=6000)
    args = parser.parse_args()

    # 1. 加载评测集
    items = []
    with Path(args.dataset).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        raise SystemExit("评测集为空")
    print(f"加载评测集 {len(items)} 题（config={args.config}, k={args.k}, fetch_k={args.fetch_k}）")

    # 2. 连接数据库与 Milvus
    try:
        conn = psycopg.connect(
            host=settings.db.host,
            port=settings.db.port,
            dbname=settings.db.name,
            user=settings.db.user,
            password=settings.db.password,
            connect_timeout=5,
            row_factory=dict_row,
        )
    except Exception as exc:
        raise SystemExit(f"连接 PostgreSQL 失败（请先启动虚拟机/docker）：{exc}") from exc

    with conn.cursor() as cur:
        cur.execute("select id, name, clause_name from products")
        products = cur.fetchall()
    clause_to_product = {normalize(p["clause_name"]): p for p in products}
    if not clause_to_product:
        raise SystemExit("products 表为空")

    try:
        vector_store = build_vector_store()
    except Exception as exc:
        raise SystemExit(f"连接 Milvus 失败（请先启动虚拟机/docker）：{exc}") from exc

    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    # 3. 预热：检索一次 + LLM 一次
    warmup_item = next((it for it in items if it.get("answerable", True)), items[0])
    warmup_product = clause_to_product.get(normalize(warmup_item.get("clause_name", "")))
    try:
        if warmup_product is not None:
            retrieve(args.config, vector_store, "犹豫期是多久", warmup_product["id"], args.k, args.fetch_k)
        model.invoke("只回复两个字母：OK")
        print("预热完成")
    except Exception as exc:
        raise SystemExit(f"预热失败（检查 Milvus/Ollama/DeepSeek 是否可用）：{exc}") from exc

    parent_cache: dict[str, dict] = {}
    details: list[dict] = []

    # 4. 逐题作答并评测
    for index, item in enumerate(items, start=1):
        product = clause_to_product.get(normalize(item.get("clause_name", "")))
        if product is None:
            print(f"[跳过] {item.get('id')} 找不到产品：{item.get('clause_name')!r}")
            continue
        product_id = item.get("product_id") or product["id"]
        question = item["question"]
        answerable = bool(item.get("answerable", True))

        # 4.1 检索
        t0 = time.perf_counter()
        docs = retrieve(args.config, vector_store, question, product_id, args.k, args.fetch_k)
        ordered_parent_ids: list[str] = []
        for doc in docs:
            pid = str(doc.metadata.get("parent_id"))
            if pid not in ordered_parent_ids:
                ordered_parent_ids.append(pid)
        fetch_parent_rows(conn, ordered_parent_ids, parent_cache)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # 4.2 组装带编号的来源
        refs: list[tuple[str, dict]] = []
        for idx, pid in enumerate(ordered_parent_ids, start=1):
            parent = parent_cache.get(pid)
            if parent:
                refs.append((f"ref-{idx:03d}", parent))

        context = build_context(
            product_name=product["name"],
            clause_name=product["clause_name"],
            question=question,
            refs=refs,
            max_source_chars=args.max_source_chars,
        )

        # 4.3 模型作答
        t1 = time.perf_counter()
        response = model.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=context)]
        )
        llm_ms = (time.perf_counter() - t1) * 1000
        answer = response.content if isinstance(response.content, str) else str(response.content)
        answer = answer.strip()

        # 4.4 指标
        cited = extract_citations(answer)
        known_refs = {ref_id for ref_id, _ in refs}
        valid_cited = [c for c in cited if c in known_refs]
        invalid_cited = [c for c in cited if c not in known_refs]
        gold = gold_ref_ids(item, refs) if answerable else set()

        if answerable:
            citation_precision = (
                len(set(valid_cited) & gold) / len(cited) if cited else 0.0
            )
            citation_hit = bool(set(valid_cited) & gold)
            keywords = [str(k) for k in item.get("answer_keywords") or [] if normalize(str(k))]
            norm_answer = normalize(answer)
            if keywords:
                kw_hits = [normalize(k) in norm_answer for k in keywords]
                keyword_coverage = sum(kw_hits) / len(keywords)
                keyword_full_hit = all(kw_hits)
            else:
                keyword_coverage = None
                keyword_full_hit = None
            refused = None
        else:
            citation_precision = None
            citation_hit = None
            keyword_coverage = None
            keyword_full_hit = None
            refused = is_refusal(answer)

        total_latency_ms = retrieval_ms + llm_ms
        details.append(
            {
                "id": item.get("id"),
                "type": item.get("type"),
                "question": question,
                "clause_name": item.get("clause_name"),
                "answerable": answerable,
                "answer": answer,
                "cited_refs": cited,
                "invalid_cited_refs": invalid_cited,
                "gold_refs": sorted(gold),
                "citation_precision": citation_precision,
                "citation_hit": citation_hit,
                "keyword_coverage": keyword_coverage,
                "keyword_full_hit": keyword_full_hit,
                "refused": refused,
                "retrieved_parent_count": len(refs),
                "retrieval_ms": round(retrieval_ms, 1),
                "llm_ms": round(llm_ms, 1),
                "total_latency_ms": round(total_latency_ms, 1),
            }
        )
        if index % 5 == 0 or index == len(items):
            print(f"  {index}/{len(items)} 已评测")

    conn.close()

    # 5. 汇总
    answerable_items = [d for d in details if d["answerable"]]
    no_answer_items = [d for d in details if not d["answerable"]]
    summary = {
        "config": args.config,
        f"k": args.k,
        "n_total": len(details),
        "n_answerable": len(answerable_items),
        "n_no_answer": len(no_answer_items),
        "citation_precision": mean([d["citation_precision"] for d in answerable_items]),
        "citation_hit_rate": mean([1.0 if d["citation_hit"] else 0.0 for d in answerable_items]),
        "answer_keyword_coverage": mean(
            [d["keyword_coverage"] for d in answerable_items if d["keyword_coverage"] is not None]
        ),
        "answer_keyword_full_hit_rate": mean(
            [1.0 if d["keyword_full_hit"] else 0.0 for d in answerable_items if d["keyword_full_hit"] is not None]
        ),
        "refusal_accuracy": mean([1.0 if d["refused"] else 0.0 for d in no_answer_items]),
        "latency_total_p50_ms": round(percentile([d["total_latency_ms"] for d in details], 50), 1),
        "latency_total_p95_ms": round(percentile([d["total_latency_ms"] for d in details], 95), 1),
        "latency_retrieval_p50_ms": round(percentile([d["retrieval_ms"] for d in details], 50), 1),
        "latency_retrieval_p95_ms": round(percentile([d["retrieval_ms"] for d in details], 95), 1),
        "latency_llm_p50_ms": round(percentile([d["llm_ms"] for d in details], 50), 1),
        "latency_llm_p95_ms": round(percentile([d["llm_ms"] for d in details], 95), 1),
    }

    print("\n| 指标 | 结果 |\n| --- | ---: |")
    print(f"| 样本（可答 / 无答案） | {summary['n_answerable']} / {summary['n_no_answer']} |")
    print(f"| 引用正确率（被引来源命中期望依据比例） | {summary['citation_precision']:.2%} |")
    print(f"| 引用命中率（至少引用一个正确依据） | {summary['citation_hit_rate']:.2%} |")
    print(f"| 答案关键词覆盖率 | {summary['answer_keyword_coverage']:.2%} |")
    print(f"| 答案关键词全命中率 | {summary['answer_keyword_full_hit_rate']:.2%} |")
    print(f"| 无答案拒答正确率 | {summary['refusal_accuracy']:.2%} |")
    print(f"| 端到端 P50 / P95 (ms) | {summary['latency_total_p50_ms']} / {summary['latency_total_p95_ms']} |")
    print(f"| 检索 P50 / P95 (ms) | {summary['latency_retrieval_p50_ms']} / {summary['latency_retrieval_p95_ms']} |")
    print(f"| LLM P50 / P95 (ms) | {summary['latency_llm_p50_ms']} / {summary['latency_llm_p95_ms']} |")

    output = {
        "meta": {
            "dataset": str(args.dataset),
            "config": args.config,
            "k": args.k,
            "fetch_k": args.fetch_k,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": summary,
        "details": details,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{output_path}")


if __name__ == "__main__":
    main()
