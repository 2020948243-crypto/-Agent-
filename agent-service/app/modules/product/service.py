from decimal import Decimal

from aiostream import await_
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository


class ProductService:
    def __init__(self, session:AsyncSession):
        self.session = session
        self.repository = ProductRepository(self.session)

    async def list_products(
            self,
            category: str | None = None,
        ) -> list[Product]:
            return await self.repository.find_by_category(category)

    async def list_candidates(
            self,
            categories: list[str],
            premium_min:Decimal | None,
            limit_per_category: int,
    )->list[Product]:
        candidate_products:list[Product]=[]

        for category in dict.fromkeys(categories):
            products = await self.repository.find_limited_by_category(
                category=category,
                premium_min=premium_min,
                limit=limit_per_category,
            )
            candidate_products.extend(products)

        return candidate_products

    async def search_by_name(self, keyword: str, limit: int = 5) -> list[Product]:
        return await self.repository.find_by_name(keyword, limit)

    async def get_by_id(self,id:int):
        return await self.repository.find_by_id(id)