from typing import Annotated

from fastapi import APIRouter, Header, Depends, Request
from fastapi.sse import EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService

router = APIRouter(
    prefix="/api/v1/chat",
    tags=["与AI对话接口"]
)
def get_chat_service(
        # 带默认值的参数后面不能跟不带默认值的参数
        request: Request,
        session: AsyncSession = Depends(get_session)
) -> ChatService:
    # 创建ChatService
    agent = request.app.state.agent
    return ChatService(session, agent)


@router.post("",response_class=EventSourceResponse)
async def chat(
        request: ChatRequest,
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatService = Depends(get_chat_service),
):
    async for sse in service.chat_stream(user_id, request):
        yield sse
