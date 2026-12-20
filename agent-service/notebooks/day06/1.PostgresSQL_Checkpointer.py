import asyncio

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from app.core.config import settings

load_dotenv()

pool = None
checkpointer = None
agent = None
config = {"configurable": {"thread_id": "thread-1"}}


async def main():
    global pool, checkpointer, agent

    # 1. 创建连接池（注意 conninfo 用 checkpoint_url，没有 +asyncpg）
    pool = AsyncConnectionPool(
        conninfo=settings.db.checkpoint_url,
        min_size=1,
        max_size=5,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=False,
    )
    await pool.open()
    await pool.wait()
    print("连接池就绪")

    # 2. 初始化 checkpointer 并建表
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    print("checkpointer 建表完成")

    # 3. 创建 agent
    model = init_chat_model(
        settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )
    agent = create_agent(model=model, tools=[], checkpointer=checkpointer)

    # 4. 第一轮：告诉它信息
    r1 = await agent.ainvoke(
        {"messages": [HumanMessage(content="我叫小明，在北京")]},
        config=config,
    )
    print("第1轮:", r1["messages"][-1].content)

    # 5. 第二轮：看它记不记得
    r2 = await agent.ainvoke(
        {"messages": [HumanMessage(content="我叫什么？在哪？")]},
        config=config,
    )
    print("第2轮:", r2["messages"][-1].content)


# Windows 上必须用 Selector 循环，psycopg 不支持 Proactor
loop = asyncio.SelectorEventLoop()
loop.run_until_complete(main())
