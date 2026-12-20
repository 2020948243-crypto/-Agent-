"""检索层评测：对比 纯稠密 / 混合召回(RRF) / 混合召回+重排 三种配置。

用法（在 agent-service 目录下，先确保 PostgreSQL 与 Milvus 可用）：
    python scripts/eval/eval_retrieval.py
    python scripts/eval/eval_retrieval.py --k 5 --fetch-k 10 --output data/eval/retrieval_eval.json

指标说明：
- Recall@K：期望依据（父块或小节）是否进入 Top-K 个返回父块；跨条款题按小节命中比例计。
- 命中率：至少命中一个期望依据的题目占比。
- MRR：第一个命中依据排名的倒数均值。
- 跨产品泄露率：返回的父块中，product_id 不属于目标产品的比例（应恒为 0，因为检索带 product_id 过滤）。
- P50 / P95 延迟：单次检索（含 query embedding / 稀疏检索 / 重排）耗时，单位毫秒。

说明：no_answer 题在检索层没有唯一期望依据，只计入延迟与泄露率；
拒答正确率与引用正确率需要回答层评测（后续脚本）。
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
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings
from pymilvus import Function, FunctionType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings  # noqa: E402

CONFIG_CHOICES = ("dense_only", "hybrid_rrf", "hybrid_rerank")


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def create_reranker(query: str) -> Function:
    """与 app/rag/retriever.py 中保持一致的语义重排配置"""
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": "qwen3.7-text-rerank",
            "queries": [query],
            "max_client_batch_size": 5,
        },
    )


def build_vector_store() -> Milvus:
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
    return Milvus(
        embedding_function=embeddings,
        collection_name="insurance_collection",
        builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


def percentile(values: list[float], p: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[index]


def parent_matches_unit(parent: dict, unit: str, keywords: list[str]) -> bool:
    """判断一个父块是否命中某个期望证据单元。

    - 有期望小节时：小节标题出现在 section_path 里，或出现在父块正文的 Markdown
      标题行里（父子块只按 h1~h4 切分，h5/h6 子条款标题会留在父块正文，如
      "##### 1.5.1.2 中度疾病保险金"，也要算命中）。
    - 没有小节只有关键词时：看父块正文是否包含全部关键词。
    """
    if unit:
        token = normalize(unit)
        path = normalize("".join(parent.get("section_path") or []))
        if token in path:
            return True
        for line in (parent.get("content") or "").splitlines():
            stripped = line.strip()
            if stripped.startswith("#") and token in normalize(stripped):
                return True
        return False
    content = normalize(parent.get("content") or "")
    kws = [normalize(k) for k in keywords if normalize(k)]
    return bool(kws) and all(k in content for k in kws)


def evaluate_item(
    item: dict,
    ordered_parent_ids: list[str],
    parent_rows: dict[str, dict],
) -> dict:
    """计算单题命中情况；返回 recall / hit / rr（0~1）与命中细节"""
    # 1. 优先用父块 ID 标注（由 PG parent_chunks 生成的题）
    expected_parent_ids = [str(x) for x in item.get("expected_parent_ids") or []]
    if expected_parent_ids:
        ranks = [
            ordered_parent_ids.index(pid) + 1
            for pid in expected_parent_ids
            if pid in ordered_parent_ids
        ]
        recall = len(ranks) / len(expected_parent_ids)
        return {
            "recall": recall,
            "hit": recall > 0,
            "rr": (1.0 / min(ranks)) if ranks else 0.0,
        }

    # 2. 否则用期望小节 / 关键词标注（PDF 种子集）
    sections = [s for s in (item.get("expected_sections") or []) if normalize(str(s))]
    keywords = [str(k) for k in (item.get("answer_keywords") or [])]
    if not sections and not keywords:
        return {"recall": None, "hit": None, "rr": None}

    units: list[tuple[str, list[str]]] = (
        [(str(s), []) for s in sections]
        if sections
        else [("", keywords)]
    )
    matched_units = 0
    first_hit_rank: int | None = None
    for unit, kws in units:
        unit_hit_rank: int | None = None
        for rank, pid in enumerate(ordered_parent_ids, start=1):
            parent = parent_rows.get(pid)
            if parent and parent_matches_unit(parent, unit, kws):
                unit_hit_rank = rank
                break
        if unit_hit_rank is not None:
            matched_units += 1
            if first_hit_rank is None or unit_hit_rank < first_hit_rank:
                first_hit_rank = unit_hit_rank

    recall = matched_units / len(units)
    return {
        "recall": recall,
        "hit": recall > 0,
        "rr": (1.0 / first_hit_rank) if first_hit_rank else 0.0,
    }


def fetch_parent_rows(
    conn: psycopg.Connection,
    parent_ids: list[str],
    cache: dict[str, dict],
) -> None:
    missing = [pid for pid in parent_ids if pid not in cache]
    if not missing:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                select id::text as id, product_id, section_path, content
                from parent_chunks
                where id::text = ANY(%s)
                """,
                (missing,),
            )
            for row in cur.fetchall():
                cache[row["id"]] = row
    except Exception as exc:
        raise SystemExit(f"查询 parent_chunks 失败，请确认 PostgreSQL 可用：{exc}") from exc
    for pid in missing:
        cache.setdefault(pid, None)  # 防止重复查不存在的 id


def retrieve(
    config_name: str,
    vector_store: Milvus,
    query: str,
    product_id: int,
    k: int,
    fetch_k: int,
) -> list[dict]:
    """返回按顺序排列的命中子块 Document 列表（只保留有 parent_id 元数据的）"""
    expr = f"product_id=={product_id}"
    if config_name == "dense_only":
        # 纯稠密：直接走 pymilvus 在 dense 字段上检索
        # （langchain_milvus 的 _collection_search 不支持双向量 collection，会直接断言失败）
        embedding = vector_store.embedding_func.embed_query(query)
        search_params = vector_store.search_params
        if isinstance(search_params, list):
            dense_search_params = search_params[0] if search_params else {"metric_type": "L2", "params": {}}
        else:
            dense_search_params = search_params or {"metric_type": "L2", "params": {}}
        raw = vector_store.client.search(
            collection_name=vector_store.collection_name,
            data=[embedding],
            anns_field="dense",
            limit=k,
            filter=expr,
            output_fields=vector_store._get_output_fields(),
            search_params=dense_search_params,
        )
        pairs = vector_store._parse_documents_from_search_results(raw)
    elif config_name == "hybrid_rrf":
        # 混合召回：dense + BM25 两路，用 RRF 融合，不接语义重排
        raw = vector_store._collection_hybrid_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            expr=expr,
            ranker_type="rrf",
        )
        pairs = vector_store._parse_documents_from_search_results(raw)
    elif config_name == "hybrid_rerank":
        # 当前线上配置：混合召回 + dashscope 语义重排
        raw = vector_store._collection_hybrid_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            expr=expr,
            reranker=create_reranker(query),
        )
        pairs = vector_store._parse_documents_from_search_results(raw)
    else:
        raise ValueError(f"未知配置：{config_name}")

    docs = []
    for doc, _score in pairs:
        if doc.metadata.get("parent_id") is not None:
            docs.append(doc)
    return docs


def aggregate(config: str, results: list[dict], k: int) -> dict:
    answerable = [r for r in results if r["answerable"] and r["recall"] is not None]
    recalls = [r["recall"] for r in answerable]
    hits = [1.0 if r["hit"] else 0.0 for r in answerable]
    rrs = [r["rr"] for r in answerable]
    latencies = [r["latency_ms"] for r in results]
    leak_num = sum(r["leak_count"] for r in results)
    leak_den = sum(r["returned_count"] for r in results)

    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    by_type: dict[str, dict] = {}
    for qtype in sorted({r["type"] for r in answerable}):
        subset = [r for r in answerable if r["type"] == qtype]
        by_type[qtype] = {
            "count": len(subset),
            "recall": _mean([r["recall"] for r in subset]),
            "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in subset]),
            "mrr": _mean([r["rr"] for r in subset]),
        }

    return {
        "config": config,
        f"recall@{k}": _mean(recalls),
        "hit_rate": _mean(hits),
        "mrr": _mean(rrs),
        "leak_rate": round(leak_num / leak_den, 4) if leak_den else 0.0,
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "n_total": len(results),
        "n_answerable": len(answerable),
        "by_type": by_type,
    }


def load_dataset(path: Path, types: set[str] | None) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if types and item.get("type") not in types:
                continue
            items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "eval" / "qa_seed.jsonl"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"))
    parser.add_argument("--configs", default=",".join(CONFIG_CHOICES))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--fetch-k", type=int, default=10)
    parser.add_argument("--types", default="", help="逗号分隔，如 single_clause,cross_clause；留空=全部")
    args = parser.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for config in configs:
        if config not in CONFIG_CHOICES:
            raise SystemExit(f"未知配置 {config}，可选：{CONFIG_CHOICES}")
    types = {t.strip() for t in args.types.split(",") if t.strip()} or None

    items = load_dataset(Path(args.dataset), types)
    if not items:
        raise SystemExit("评测集为空")
    print(f"加载评测集 {len(items)} 题（k={args.k}, fetch_k={args.fetch_k}）")

    # 1. 连接数据库：建立产品映射（clause_name -> product_id），并读取父块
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
        raise SystemExit("products 表为空，无法解析题目对应的产品")

    # 2. 连接 Milvus / Ollama embedding
    try:
        vector_store = build_vector_store()
    except Exception as exc:
        raise SystemExit(f"连接 Milvus 失败（请先启动虚拟机/docker）：{exc}") from exc

    parent_cache: dict[str, dict] = {}
    all_results: dict[str, list[dict]] = {config: [] for config in configs}

    # 3. 逐配置评测
    for config in configs:
        print(f"\n=== 配置：{config} ===")
        # 预热一次，避免第一次请求的模型加载耗时污染 P95
        warmup_item = next((it for it in items if it.get("answerable", True)), items[0])
        warmup_product = clause_to_product.get(normalize(warmup_item.get("clause_name", "")))
        if warmup_product is not None:
            try:
                retrieve(config, vector_store, "犹豫期是多久", warmup_product["id"], args.k, args.fetch_k)
                print("预热完成")
            except Exception as exc:
                raise SystemExit(f"Milvus 检索失败（{config}）：{exc}") from exc

        for index, item in enumerate(items, start=1):
            product = clause_to_product.get(normalize(item.get("clause_name", "")))
            if product is None:
                print(f"  [跳过] {item.get('id')} 找不到 clause_name={item.get('clause_name')!r} 对应的产品")
                continue
            product_id = item.get("product_id") or product["id"]

            started = time.perf_counter()
            docs = retrieve(config, vector_store, item["question"], product_id, args.k, args.fetch_k)
            latency_ms = (time.perf_counter() - started) * 1000

            # 子块按顺序去重成父块顺序（与 ParentChunkRetriever 的组装顺序一致）
            ordered_parent_ids: list[str] = []
            for doc in docs:
                pid = str(doc.metadata.get("parent_id"))
                if pid not in ordered_parent_ids:
                    ordered_parent_ids.append(pid)

            fetch_parent_rows(conn, ordered_parent_ids, parent_cache)
            parent_rows = {pid: parent_cache.get(pid) for pid in ordered_parent_ids}
            returned_rows = [row for row in parent_rows.values() if row]
            leak_count = sum(1 for row in returned_rows if row["product_id"] != product_id)

            answerable = bool(item.get("answerable", True))
            eval_result = (
                evaluate_item(item, ordered_parent_ids, parent_rows)
                if answerable
                else {"recall": None, "hit": None, "rr": None}
            )
            record = {
                "id": item.get("id"),
                "type": item.get("type"),
                "question": item["question"],
                "clause_name": item.get("clause_name"),
                "product_id": product_id,
                "answerable": answerable,
                "latency_ms": round(latency_ms, 1),
                "returned_parent_ids": ordered_parent_ids,
                "returned_count": len(returned_rows),
                "leak_count": leak_count,
                **eval_result,
            }
            all_results[config].append(record)
            if index % 10 == 0 or index == len(items):
                print(f"  {index}/{len(items)} 已评测")

    conn.close()

    # 4. 汇总并输出
    summaries = [aggregate(config, all_results[config], args.k) for config in configs]

    header = (
        f"| 配置 | 可答题数 | Recall@{args.k} | 命中率 | MRR | 跨产品泄露率 | P50(ms) | P95(ms) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for s in summaries:
        lines.append(
            f"| {s['config']} | {s['n_answerable']} | {s['recall@' + str(args.k)]:.2%} | "
            f"{s['hit_rate']:.2%} | {s['mrr']:.3f} | {s['leak_rate']:.2%} | "
            f"{s['latency_p50_ms']} | {s['latency_p95_ms']} |"
        )
    table = "\n".join(lines)
    print("\n" + table)

    for s in summaries:
        if s["by_type"]:
            parts = [
                f"{qtype}: n={m['count']} Recall={m['recall']:.2%} MRR={m['mrr']:.3f}"
                for qtype, m in s["by_type"].items()
            ]
            print(f"[{s['config']}] " + " | ".join(parts))

    output = {
        "meta": {
            "dataset": str(args.dataset),
            "k": args.k,
            "fetch_k": args.fetch_k,
            "configs": configs,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": summaries,
        "details": all_results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{output_path}")


if __name__ == "__main__":
    main()
