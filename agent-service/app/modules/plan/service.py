from decimal import Decimal
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.plan.models import InsurancePlan, InsurancePlanItem
from app.modules.plan.repository import InsurancePlanRepository
from app.modules.plan.schemas import PlanItemInput
from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository


def _to_float(value: Decimal | None) -> float | None:
    return float(value) if value is not None else None


class InsurancePlanService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = InsurancePlanRepository(session)

    async def save_plan(
            self,
            *,
            user_id: int,
            plan_name: str,
            summary: str | None,
            items: list[PlanItemInput],
            insured_profile: dict | None = None,
            annual_premium_budget: Decimal | None = None,
    ) -> dict:
        if not items:
            raise ValueError("保险方案至少要包含一个产品，请先查询候选产品后再保存。")

        # 1.同一个产品在一个方案里只能出现一次，按传入顺序去重
        item_map: dict[int, PlanItemInput] = {}
        for item in items:
            item_map.setdefault(item.product_id, item)
        product_ids = list(item_map.keys())

        # 2.校验产品ID真实存在且上架，挡掉模型编造的ID
        products = await ProductRepository(self.session).find_by_ids(product_ids)
        product_map: dict[int, Product] = {product.id: product for product in products}
        missing_ids = [pid for pid in product_ids if pid not in product_map]
        if missing_ids:
            raise ValueError(
                f"以下产品不存在或已下架：{missing_ids}，"
                "只能使用 query_candidate_products 返回的产品ID。"
            )

        # 3.保存方案主表
        plan = InsurancePlan(
            id=uuid4(),
            user_id=user_id,
            plan_name=plan_name.strip() or "推荐保险方案",
            summary=summary,
            insured_profile=insured_profile or {},
            annual_premium_budget=annual_premium_budget,
        )
        await self.repository.add(plan)

        # 4.保存方案产品项
        plan_items = [
            InsurancePlanItem(
                id=uuid4(),
                plan_id=plan.id,
                product_id=item.product_id,
                priority=item.priority,
                recommendation_reason=item.recommendation_reason,
                annual_premium_budget=item.annual_premium_budget,
            )
            for item in item_map.values()
        ]
        await self.repository.add_items(plan_items)

        # 5.组装返回结果（给模型 + 给前端展示），统一转成JSON友好类型
        plan_items.sort(key=lambda item: item.priority)
        return {
            "plan_id": str(plan.id),
            "plan_name": plan.plan_name,
            "summary": plan.summary,
            "insured_profile": plan.insured_profile,
            "annual_premium_budget": _to_float(plan.annual_premium_budget),
            "status": plan.status,
            "items": [
                {
                    "id": str(item.id),
                    "item_id": str(item.id),
                    "plan_id": str(plan.id),
                    "product_id": item.product_id,
                    "name": product_map[item.product_id].name,
                    "category": product_map[item.product_id].category,
                    "image_url": product_map[item.product_id].image_url,
                    "description": product_map[item.product_id].description,
                    "min_premium": _to_float(product_map[item.product_id].min_premium),
                    "highlights": product_map[item.product_id].highlights or [],
                    "priority": item.priority,
                    "recommendation_reason": item.recommendation_reason,
                    "annual_premium_budget": _to_float(item.annual_premium_budget),
                    "status": item.status,
                }
                for item in plan_items
            ],
        }
