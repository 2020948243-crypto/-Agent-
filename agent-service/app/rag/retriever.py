from langchain_milvus import Milvus
from pymilvus import Function, FunctionType
from app.infra.database import  AsyncSessionFactory

from app.core.logging import get_logger
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository

logger = get_logger(__name__)

def  create_reranker(query: str):
    return Function(
        name="dashscope_semantic_ranker",  # ranker名词，唯一即可
        input_field_names=["text"],  # 原始文档字段
        function_type=FunctionType.RERANK,  # ranker类型，这里是固定值
        params={
            "reranker": "model",  # rerank类型，基于模型rerank，也就是cross-encoder
            "provider": "ali",  # rerank模型提供者
            "model_name": "qwen3.7-text-rerank",  # rerank模型名称
            "queries": [query],  # 查询条件
            "max_client_batch_size": 5,  # 向模型发送请求时的批处理限制
        },
    )

class ParentChunkRetriever:
    def __init__(self,vector_store:Milvus):
        self.vector_store = vector_store
        logger.info("RAG Retriever 初始化完成~")

    async def retrieve(self,query:str,k:int,product_id:int)->list[ParentChunk]:
        # 1.在指定产品内混合检索并重排，召回子块
        child_chunks = await self.vector_store.asimilarity_search(
            query=query,
            k=k,
            fetch_k=10,
            expr=f"product_id=={product_id}",
            reranker = create_reranker(query)
        )

        #print(child_chunks)
        # 2.提取parent_id批量查询父块
        parent_ids = list(
            # 用dict.fromkeys对parent_id滤重
            dict.fromkeys(
                child.metadata["parent_id"]
                for child in child_chunks
            )
        )
        #print(parent_ids)

        if not parent_ids:
            return []

        # 3.根据parent_id批量查询父块
        async with AsyncSessionFactory() as session:
            repository = ParentChunkRepository(session)
            parent_chunks = await repository.list_by_ids(parent_ids)


        # 4.按照子块召回顺序组装父文档

        parent_chunk_map ={
            # 字典的 key 必须类型一致，所以两边都统一成 str。
            # 否则 map[UUID(...)] 和 map["..."] 是两把不同的钥匙，查不到
            str(parent.id):parent
            for parent in parent_chunks
        }
        return[
            parent_chunk_map[str(parent_id)]
            for parent_id in parent_ids
        ]