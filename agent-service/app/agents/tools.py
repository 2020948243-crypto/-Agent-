import json
from decimal import Decimal

from fastapi.encoders import jsonable_encoder
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.config import get_stream_writer

from app.infra.database import AsyncSessionFactory
from app.modules.plan.schemas import PlanItemInput
from app.modules.plan.service import InsurancePlanService
from app.modules.product.models import Product
from app.modules.product.service import ProductService
from app.rag import retriever


@tool
async def query_candidate_products(
        categories: list[str],
        premium_min: Decimal | None = None,
        limit_per_category: int = 5,
):
    """
    根据险种和保费条件查询可用于推荐的候选保险产品。当用户咨询具体保险产品或需要保险产品推荐时使用。

    Args:
        categories: 产品分类列表，可选值为 medical、critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """
    async with AsyncSessionFactory() as session:
        # 1.初始化Service
        service = ProductService(session)
        # 2.调用Service的方法得到候选产品
        products: list[Product] = await service.list_candidates(
            categories=categories,
            premium_min=premium_min,
            limit_per_category=limit_per_category,
        )
        # 3.将候选产品转成json格式返回给ai
        return jsonable_encoder(products)


@tool
async def query_product_clause(
        query: str,
        k: int = 5,
        product_id: int | None = None,
        product_name: str | None = None,
):
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        product_name: 保险产品名称或关键词，例如"达尔文12号"。不知道 product_id 时传这个。
        product_id: 保险产品ID。上下文里已经有 ID 时可直接传。
        k: 检索条数，默认 5
    """

    async with AsyncSessionFactory() as session:
        service = ProductService(session)

        # 1. 没有 id 就按名字解析
        if product_id is None:
            if not product_name:
                return "请提供产品名称或 product_id。"
            products = await service.search_by_name(product_name)
            if not products:
                return f"没有找到名称包含「{product_name}」的产品，请和用户确认产品名称。"
            if len(products) > 1:
                # 多个匹配 → 让模型/用户确认，不要瞎选一个
                return json.dumps(
                    [{"id": p.id, "name": p.name} for p in products],
                    ensure_ascii=False,
                )
            product_id = products[0].id
        else:
            # 2. 校验 id 存在（挡掉模型编的 id）
            product = await service.get_by_id(product_id)
            if product is None:
                return f"不存在 id={product_id} 的产品，请按产品名称重新查询。"
            
    chunks = await retriever.retrieve(query, k, product_id)
    if not chunks:
        return "没有检索到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把sources写到自定义事件中
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)


@tool
async def save_plan(
        plan_name: str,
        summary: str,
        items: list[PlanItemInput],
        config: RunnableConfig,
        insured_profile: dict | None = None,
        annual_premium_budget: Decimal | None = None,
) -> str:
    """把推荐好的保险组合方案保存到数据库，并返回方案ID。

    Args:
        plan_name: 方案名称，例如"30岁女性重疾+医疗保障方案"。
        summary: 方案整体说明，概括推荐思路。
        items: 方案包含的产品项列表，每项必须包含 product_id 和 recommendation_reason，product_id 必须来自 query_candidate_products 的返回结果。
        insured_profile: 推荐时使用的被保险人画像，例如年龄、性别、职业、预算等情况，可选。
        annual_premium_budget: 组合年缴预算参考（元），可选。
    """
    # 1.从运行时配置中读取当前用户ID（由ChatService在调用图时写入configurable）
    user_id = (config or {}).get("configurable", {}).get("user_id")
    if user_id is None:
        return "无法获取当前用户信息，暂时不能保存方案。"

    # 2.保存方案（产品ID合法性校验在Service里做）
    try:
        async with AsyncSessionFactory() as session:
            async with session.begin():
                service = InsurancePlanService(session)
                result = await service.save_plan(
                    user_id=user_id,
                    plan_name=plan_name,
                    summary=summary,
                    items=items,
                    insured_profile=insured_profile,
                    annual_premium_budget=annual_premium_budget,
                )
    except ValueError as exc:
        # 参数问题直接告诉模型，让模型修正后重试
        return str(exc)

    # 3.把方案产品项写入自定义事件，前端据此展示方案卡片
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": {"plan_items": result["items"]}})

    # 4.以JSON格式返回给模型
    return json.dumps(result, ensure_ascii=False)
