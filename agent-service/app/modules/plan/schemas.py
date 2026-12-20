from decimal import Decimal

from pydantic import BaseModel, Field


class PlanItemInput(BaseModel):
    """大模型传入的方案产品项"""

    product_id: int = Field(description="保险产品ID，必须来自 query_candidate_products 的返回结果")
    recommendation_reason: str = Field(description="推荐该产品的理由，结合用户画像说明")
    priority: int = Field(default=1, ge=1, description="方案内展示顺序，数字越小越靠前")
    annual_premium_budget: Decimal | None = Field(
        default=None,
        ge=0,
        description="该产品的年缴预算参考（元），可选",
    )
