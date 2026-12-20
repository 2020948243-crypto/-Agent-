from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.models import Product


# async:
# 等数据库返回（查、写）
# 等 HTTP 接口响应
# 等大模型生成完
# 等文件 / 网络流读完
class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_by_category(
            self,
            category: str | None = None,
    ) -> list[Product]:
        # 1.组装查询条件
        conditions = [Product.status == 'active']

        if category:
            conditions.append(Product.category == category)

        # 2.查询产品列表
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
        )

        return products.all()

    async def find_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int,
    )->list[Product]:
        conditions = [
            Product.status == 'active',
            Product.category == category,
        ]

        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)

        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )

        return products.all()

    async def find_by_name(self, keyword: str, limit: int = 5) -> list[Product]:
        products = await self.session.scalars(
            select(Product)
            .where(Product.status == "active", Product.name.ilike(f"%{keyword}%"))
            .order_by(Product.id.asc())
            .limit(limit)
        )
        return products.all()

    async def find_by_id(self, id):
        pruduct = await self.session.scalar(
            select(Product)
            .where(Product.id == id)
        )

        return pruduct

    async def find_by_ids(self, ids: list[int]) -> list[Product]:
        if not ids:
            return []
        products = await self.session.scalars(
            select(Product)
            .where(Product.id.in_(ids), Product.status == "active")
        )
        return list(products.all())