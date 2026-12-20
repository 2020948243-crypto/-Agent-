from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage
from aiostream import stream as astream
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.modules.chat.schema import ChatRequest
from app.modules.chat_thread.exceptions import ChatThreadNotFountError
from app.modules.chat_thread.repository import ChatThreadRepository

logger = get_logger(__name__)


class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def chat_stream(
            self,
            user_id: int,
            request: ChatRequest,
    ) -> str:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFountError()

        # 2.调用Agent
        # 2.1. 消息输入
        _input = {"messages": [HumanMessage(content=request.message)]}
        # 2.2. thread_id实现会话记忆；user_id供工具（如save_plan）读取当前用户
        config = {
            "configurable": {
                "thread_id": str(request.thread_id),
                "user_id": user_id,
            }
        }
        # 2.3. 调用
        stream = await self.agent.astream_events(
            _input,
            config,
            version="v3",
            transformers=[CustomTransformer],
        )
        # 2.4. 只读取消息中的文本增量
        async def stream_messages():
            async for message in stream.messages:
                async for text in message.text:
                    yield ServerSentEvent(data=text,event="message")

        # 2.4 读取子图里的消息增量 + custom 事件
        async def stream_subgraphs():
            async for subgraph in stream.subgraphs:
                async def sub_messages():
                    async for message in subgraph.messages:
                        async for text in message.text:
                            yield ServerSentEvent(data=text, event="message")

                async def sub_custom():
                    async for event in subgraph.extensions['custom']:
                        if event.get('type') == 'additional_info':
                            yield ServerSentEvent(data=event.get('data'), event="additional_info")

                async with astream.merge(sub_messages(), sub_custom()).stream() as s:
                    async for event in s:
                        yield event


        # 2.4.判断是否有custom事件
        async def stream_custom():
            async for event in stream.extensions['custom']:
                if event.get('type') == 'additional_info':
                    yield ServerSentEvent(data=event.get('data'), event="additional_info")

        # 2.5.合并Message处理和custom事件处理
        merged = astream.merge(stream_messages(), stream_subgraphs(), stream_custom())
        try:
            async with merged.stream() as streamer:
                async for event in streamer:
                    yield event
        except Exception:
            # Agent执行异常时不能让流无声中断：记录日志并给前端一个error事件
            logger.exception(
                "对话流式输出异常",
                thread_id=str(request.thread_id),
                user_id=user_id,
            )
            yield ServerSentEvent(
                data="抱歉，回答生成过程中出现异常，请稍后重试。",
                event="error",
            )

        # 2.6. 返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")
