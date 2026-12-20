from decimal import Decimal

from pydantic import BaseModel


class ProductResponse(BaseModel):
    # 保险产品响应结果

    id: int
    name: str
    clause_name: str
    insurer: str
    image_url: str | None
    description: str
    min_premium: Decimal | None
    max_premium: Decimal | None
    target_group: str | None
    highlights: list[str]
    status: str

