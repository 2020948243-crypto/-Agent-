from langchain.agents import create_agent
from langchain.agents.middleware import ToolErrorMiddleware
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.agents.tools import query_candidate_products, query_product_clause, save_plan
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先调用 query_candidate_products 查询候选产品，根据用户画像推荐合适的保险组合，再调用 save_plan 保存方案。
- 调用 save_plan 时，items 中的 product_id 必须来自 query_candidate_products 的返回结果，不要编造产品ID；每个产品都要给出 recommendation_reason；用户需求还没聊清楚前不要急着保存方案。
- 如果 save_plan 返回错误提示（如产品ID不存在），按提示修正参数后重试一次；仍失败则如实告知用户。
- 回答保险产品的条款问题时，必须先调用 query_product_clause 查询对应产品的保险条款，再根据检索结果回答。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- 回答中的每个事实陈述必须紧跟[source_id]的引用标记。例如：这款产品的等待期为180天。[ref-001]
- 调用 query_product_clause 前，如果对话里没有明确出现过产品 ID，不要自己猜数字 ID，
  改用 product_name 传产品名称；如果工具返回多个候选产品，必须先向用户确认是哪一款。
- 回答要简短、精确，不要长篇大论。
"""


def _on_tool_error(exc: Exception, request) -> str:
    """把工具执行异常转成友好的ToolMessage返回给模型，避免图崩溃、避免留下悬空的tool_call"""
    tool_name = request.tool_call.get("name", "工具") if request is not None else "工具"
    logger.warning(
        "工具执行异常",
        tool_name=tool_name,
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return (
        f"工具 {tool_name} 执行失败（{type(exc).__name__}），暂时无法完成查询或保存。"
        "请如实告知用户当前无法处理，并建议稍后重试，不要编造结果。"
    )


def init_insurance_advisor():
    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )
    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[query_candidate_products, query_product_clause, save_plan],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=True,
        middleware=[ToolErrorMiddleware(on_error=_on_tool_error)],
    )

    logger.info("保险顾问Agent初始化成功~✅️")
    return agent
