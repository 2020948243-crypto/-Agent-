import asyncio
import sys
from pathlib import Path

# 以 `python scripts/ingest_rag.py` 直接运行时，保证可以导入 app 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService
from app.rag.pipeline import RAGPipeline

configure_logging(settings.logging.level)
logger = get_logger(__name__)


def build_vector_store() -> Milvus:
    # 1.初始化向量模型
    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b",
        dimensions=1024,
    )
    # 2.初始化VectorStore（Collection不存在时自动创建）
    return Milvus(
        embedding_function=embeddings,
        collection_name="insurance_collection",
        builtin_function=BM25BuiltInFunction(
            analyzer_params={"type": "chinese"}
        ),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


async def main() -> None:
    # 1.初始化VectorStore和RAG Pipeline
    vector_store = build_vector_store()
    pipeline = RAGPipeline(vector_store)
    try:
        # 2.查询所有产品
        async with AsyncSessionFactory() as session:
            products = await ProductService(session).list_products()
        logger.info(f"共查询到 {len(products)} 个产品，开始构建RAG知识库")

        # 3.逐个产品构建知识库
        for index, product in enumerate(products, start=1):
            logger.info(
                f"[{index}/{len(products)}] 正在处理产品: {product.id} {product.name}"
            )
            await pipeline.ingest(product)
            logger.info(
                f"[{index}/{len(products)}] 产品知识库构建完成: {product.id} {product.name}"
            )

        logger.info("RAG知识库构建完成✅️")
    finally:
        pipeline.close()
        await close_database()


if __name__ == "__main__":
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    asyncio.run(main(), loop_factory=loop_factory)
