"""生成 README 用的代表性问答演示（单条款 / 跨条款 / 资料不足）。

用法（在 agent-service 目录下）：
    python scripts/eval/demo_queries.py
    python scripts/eval/demo_queries.py --ids Q001,Q005,Q006 --output data/eval/demo_results.md
"""
import argparse
import json
import sys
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
    retrieve,
)
from eval_answers import (  # noqa: E402
    SYSTEM_PROMPT,
    build_context,
    extract_citations,
    gold_ref_ids,
    is_refusal,
    normalize,
)

TYPE_LABELS = {
    "single_clause": "单条款查询",
    "cross_clause": "跨条款问题",
    "no_answer": "资料不足",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default="Q001,Q005,Q006")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "eval" / "qa_seed.jsonl"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "eval" / "demo_results.md"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--fetch-k", type=int, default=10)
    args = parser.parse_args()

    wanted = [qid.strip() for qid in args.ids.split(",") if qid.strip()]
    items = {}
    with Path(args.dataset).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                items[item["id"]] = item

    conn = psycopg.connect(
        host=settings.db.host,
        port=settings.db.port,
        dbname=settings.db.name,
        user=settings.db.user,
        password=settings.db.password,
        connect_timeout=5,
        row_factory=dict_row,
    )
    with conn.cursor() as cur:
        cur.execute("select id, name, clause_name from products")
        products = cur.fetchall()
    clause_to_product = {normalize(p["clause_name"]): p for p in products}

    vector_store = build_vector_store()
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    parent_cache: dict[str, dict] = {}
    sections: list[str] = []
    for qid in wanted:
        item = items.get(qid)
        if item is None:
            print(f"[跳过] 数据集中没有 {qid}")
            continue
        product = clause_to_product.get(normalize(item.get("clause_name", "")))
        if product is None:
            print(f"[跳过] {qid} 找不到产品：{item.get('clause_name')!r}")
            continue
        product_id = product["id"]

        docs = retrieve("hybrid_rerank", vector_store, item["question"], product_id, args.k, args.fetch_k)
        ordered_parent_ids: list[str] = []
        for doc in docs:
            pid = str(doc.metadata.get("parent_id"))
            if pid not in ordered_parent_ids:
                ordered_parent_ids.append(pid)
        fetch_parent_rows(conn, ordered_parent_ids, parent_cache)
        refs: list[tuple[str, dict]] = []
        for idx, pid in enumerate(ordered_parent_ids, start=1):
            parent = parent_cache.get(pid)
            if parent:
                refs.append((f"ref-{idx:03d}", parent))

        context = build_context(
            product_name=product["name"],
            clause_name=product["clause_name"],
            question=item["question"],
            refs=refs,
            max_source_chars=6000,
        )
        response = model.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=context)])
        answer = response.content if isinstance(response.content, str) else str(response.content)
        answer = answer.strip()
        cited = extract_citations(answer)
        gold = gold_ref_ids(item, refs) if item.get("answerable", True) else set()
        ref_map = dict(refs)

        lines = [
            f"### {qid} · {TYPE_LABELS.get(item['type'], item['type'])}",
            "",
            f"**咨询产品**：{product['name']}",
            "",
            f"**问**：{item['question']}",
            "",
            f"**答**：{answer}",
            "",
            "**引用来源**：",
            "",
        ]
        for ref_id in cited:
            parent = ref_map.get(ref_id)
            if parent is None:
                lines.append(f"- `{ref_id}`（引用了不存在的来源）")
                continue
            path = " / ".join(parent.get("section_path") or [])
            role = "期望依据" if ref_id in gold else "补充条款"
            snippet = (parent.get("content") or "").replace("\n", " ")[:90]
            lines.append(f"- `{ref_id}` {product['clause_name']} · {path}（{role}）：{snippet}…")
        if not cited:
            if not item.get("answerable", True):
                lines.append("- （资料不足，未引用来源）")
            else:
                lines.append("- （模型未标注引用，需人工复核）")
        if not item.get("answerable", True):
            lines.append("")
            lines.append(f"**拒答判断**：{'通过（明确说明条款未提及/无法确认）' if is_refusal(answer) else '未识别到拒答表述'}")
        sections.append("\n".join(lines))

    conn.close()

    output_text = "\n\n".join(sections) + "\n"
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_text, encoding="utf-8")
    print(output_text)
    print(f"已保存：{output_path}")


if __name__ == "__main__":
    main()
