from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.plan.models import InsurancePlan, InsurancePlanItem


class InsurancePlanRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, plan: InsurancePlan) -> InsurancePlan:
        self.session.add(plan)
        # 先 flush 方案，保证后续方案项插入时外键 id 已生成
        await self.session.flush()
        return plan

    async def add_items(self, items: list[InsurancePlanItem]) -> None:
        self.session.add_all(items)
        await self.session.flush()
