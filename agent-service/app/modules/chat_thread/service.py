from uuid import UUID

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import config
from app.modules.chat_thread.exceptions import ChatThreadNotFountError
from app.modules.chat_thread.models import ChatThread
from app.modules.chat_thread.repository import ChatThreadRepository
from app.modules.chat_thread.schemas import ChatHistoryResponse, ChatMessageResponse


class ChatThreadService:
    def __init__(self,session:AsyncSession,agent:CompiledStateGraph):
        self.session=session
        self.repository=ChatThreadRepository(session)
        self.agent=agent

    async def add(self,user_id:int,title:str):
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            chat_thread=ChatThread(user_id=user_id,title=title)
            # 新增对象，插入数据
            await self.repository.add(chat_thread)

            return chat_thread

    async def list_by_user_id(self,user_id:int)->list[ChatThread]:
        return await self.repository.list_by_user_id(user_id)

    async def rename(
            self,
            thread_id:str,
            user_id:int,
            title:str,
    )->ChatThread:
        async with self.session.begin():
            # 1.根据thread_id和user_id查询
            thread = await self.repository.find_owned(thread_id,user_id)
            if thread is None:
                raise ChatThreadNotFountError

            # 2.查询后直接修改字段，触发数据库自动更新
            thread.title = title

            # 3.刷新数据，从数据库中取出最新值返回
            await  self.session.flush()
            await self.session.refresh(thread)

        return thread

    async def delete(
            self,
            thread_id:UUID,
            user_id:int,
    )->None:
        async with self.session.begin():
            thread = await self.repository.find_owned(thread_id,user_id)
            if thread is None:
                raise ChatThreadNotFountError

            await self.agent.checkpointer.adelete_thread((str)(thread_id))

            await self.repository.delete(thread)

    async def get_history(
            self,
            thread_id:UUID,
            user_id:int,
    )->ChatHistoryResponse:
        # 1.校验会话归属
        thread=await self.repository.find_owned(thread_id,user_id)
        if thread is None:
            raise ChatThreadNotFountError

        # 2.读取agent的最新状态
        config={"configurable":{"thread_id":str(thread_id)}}
        snapshot = await self.agent.aget_state(config)

        # 3.只保留用户信息和AI信息
        messages=[]
        for message in snapshot.values.get("messages",[]):
            if(isinstance(message,HumanMessage)):
                role="user"
            elif(isinstance(message,AIMessage)):
                role="assistant"
            else:
                continue

            if message.text:
                messages.append(
                    ChatMessageResponse(
                        role=role,
                        content=str(message.text),
                    )
                )

        return ChatHistoryResponse(
            thread_id=thread_id, messages=messages
        )