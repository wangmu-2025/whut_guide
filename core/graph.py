from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from tools.weather import get_weather
from tools.attraction import query_attraction
from tools.route import get_route
import os
from dotenv import load_dotenv
from typing import Optional, List
from pydantic import SecretStr

load_dotenv()

# 修正1：使用 SecretStr 包装 API Key
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("请在 .env 中设置 DEEPSEEK_API_KEY")

llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=SecretStr(api_key),   # 关键修正
    base_url="https://api.deepseek.com"
)

tools = [get_weather, query_attraction, get_route]
llm_with_tools = llm.bind_tools(tools)

# 修正2：history 参数类型为 Optional[List]
def ask_agent(user_message: str, history: Optional[List] = None):
    if history is None:
        history = []
    history.append(HumanMessage(content=user_message))
    response = llm_with_tools.invoke(history)
    history.append(response)
    while response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            if tool_name == "get_weather":
                result = get_weather.invoke(tool_args)
            elif tool_name == "query_attraction":
                result = query_attraction.invoke(tool_args)
            elif tool_name == "get_route":
                result = get_route.invoke(tool_args)
            else:
                result = f"未知工具: {tool_name}"
            tool_msg = ToolMessage(content=result, tool_call_id=tool_call["id"])
            history.append(tool_msg)
        response = llm_with_tools.invoke(history)
        history.append(response)
    # 确保返回的 answer 是字符串（某些情况下可能是 list，强制转换）
    answer = response.content
    if not isinstance(answer, str):
        answer = str(answer)
    return answer, history