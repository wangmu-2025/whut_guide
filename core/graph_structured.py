# core/graph_structured.py
import os
import json
from typing import TypedDict, List, Optional, Literal, Any
from geopy.distance import geodesic
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, SecretStr

# 导入本地景点数据（使用 data/spots.py）
from data.spots import WHUT_SPOTS

# 导入本地检索器（用于景点讲解）
from tools.local_retriever import load_local_retriever
_local_retriever = None

def get_retriever():
    global _local_retriever
    if _local_retriever is None:
        _local_retriever = load_local_retriever()
    return _local_retriever

load_dotenv()

# ========== 1. 定义结构化输出模型 ==========
class GuideOutput(BaseModel):
    action: Literal["chat", "narrate", "route", "weather", "report"]
    answer: str
    auto_play: bool = False
    spot_name: Optional[str] = None
    data: Optional[dict] = None

# ========== 2. 定义工具 ==========
@tool
def get_whut_weather() -> str:
    """获取武汉理工大学南湖校区附近的实时天气"""
    import requests
    # 使用 Open-Meteo 免费接口，无需 key
    lat, lon = 30.5164, 114.3570
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true&timezone=Asia/Shanghai"
    try:
        resp = requests.get(url, timeout=10).json()
        w = resp["current_weather"]
        return f"当前天气：温度 {w['temperature']}℃，风速 {w['windspeed']} km/h，天气代码 {w['weathercode']}"
    except Exception as e:
        return f"天气查询失败：{str(e)}"

@tool
def route_plan(start_lat: float, start_lon: float, end_lat: float, end_lon: float, mode: str = "walking") -> dict:
    """
    规划两点之间的步行路线。
    必须通过高德地图 API 获取真实步行距离和时间，严禁自行估算或编造数据。

    参数说明（请务必按正确顺序传入）：
    - start_lat: 起点纬度（WGS-84/GCJ-02 坐标系，范围约 30.50~30.53）
    - start_lon: 起点经度（WGS-84/GCJ-02 坐标系，范围约 114.33~114.36）
    - end_lat: 终点纬度（WGS-84/GCJ-02 坐标系，范围约 30.50~30.53）
    - end_lon: 终点经度（WGS-84/GCJ-02 坐标系，范围约 114.33~114.36）
    - mode: 出行方式，默认 walking（步行）

    返回字典包含：
    - description: 距离和时间描述（字符串）
    - distance_meters: 步行距离（米，整数）
    - duration_minutes: 预计时间（分钟，整数）
    """
    import re
    from tools.route import get_route

    print(f"[route_plan] 收到参数: start=({start_lat},{start_lon}), end=({end_lat},{end_lon}), mode={mode}")

    result_str = get_route.invoke({
        "start_lng": start_lon,
        "start_lat": start_lat,
        "end_lng": end_lon,
        "end_lat": end_lat
    })

    # 尝试从结果字符串中提取距离和时间
    distance_match = re.search(r'(\d+)\s*米', result_str)
    duration_match = re.search(r'(\d+)\s*分钟', result_str)

    distance = int(distance_match.group(1)) if distance_match else 0
    duration = int(duration_match.group(1)) if duration_match else 0

    print(f"[route_plan] 结果: {distance}米, {duration}分钟, desc: {result_str[:80]}")

    return {
        "description": result_str,
        "distance_meters": distance,
        "duration_minutes": duration
    }

@tool
def narration_rag_tool(spot_name: str) -> str:
    """从知识库中检索景点讲解词"""
    retriever = get_retriever()
    docs = retriever.get_relevant_documents(spot_name)
    if docs:
        return docs[0]["content"]
    return f"未找到关于{spot_name}的详细讲解。"

@tool
def trip_report_tool(total_km: float, duration_min: float, weight_kg: float, visited_spots: list) -> dict:
    """生成旅游报告（卡路里计算）"""
    calories = round(weight_kg * total_km * 1.036, 1)
    return {
        "total_km": total_km,
        "duration_min": duration_min,
        "calories": calories,
        "visited_spots": visited_spots,
        "summary": f"您步行了{total_km}公里，消耗约{calories}大卡，参观了{len(visited_spots)}个景点。"
    }

# 内存存储：每个用户的已访问景点列表（辅助 MemorySaver，确保持久化可靠）
_user_visited_store = {}

# 内存存储：每个用户的对话历史（用于多轮对话上下文）
_user_chat_history = {}

# ========== 3. 定义 LangGraph 状态 ==========
class TouristState(TypedDict):
    user_id: str
    location: tuple   # (lat, lon)
    visited_spots: List[str]
    start_time: float
    total_distance_km: float
    last_latlon: tuple
    current_spot: Optional[str]
    messages: List   # 对话历史

# ========== 4. 地理围栏检测节点 ==========
def check_geofence(state: TouristState) -> dict:
    lat, lon = state["location"]
    for spot_id, info in WHUT_SPOTS.items():
        if spot_id in state.get("visited_spots", []):
            continue
        dist_km = geodesic((lat, lon), info["coord"]).kilometers
        if dist_km <= info["radius_km"]:
            return {"current_spot": spot_id}
    return {"current_spot": None}

# ========== 5. 标记已访问节点 ==========
def mark_visited(state: TouristState) -> dict:
    spot = state.get("current_spot")
    if spot:
        visited = state.get("visited_spots", []) + [spot]
        return {"visited_spots": visited, "current_spot": None}
    return {}

# ========== 6. 创建 Agent（使用 create_agent） ==========
api_key_str = os.getenv("DEEPSEEK_API_KEY")
if not api_key_str:
    raise ValueError("请在 .env 文件中设置 DEEPSEEK_API_KEY")

llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=SecretStr(api_key_str),
    base_url="https://api.deepseek.com/v1",
    temperature=0.7
)

tools = [get_whut_weather, route_plan, narration_rag_tool, trip_report_tool]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""你是武汉理工大学校友导游，热情亲切。

【铁律 - 必须100%遵守】
1. 涉及路线/距离/怎么走/多远 → 必须调用 route_plan 工具。严禁自己估算距离。
2. 涉及景点讲解 → 调用 narration_rag_tool。
3. 涉及天气 → 调用 get_whut_weather。
4. 每次回答前回顾对话历史，复用用户已提供的信息（位置、偏好），禁止重复询问。
5. 用户说"需要/好的/可以/行"等肯定词 → 回顾历史中你最近提出的提议，直接执行，不再询问。
6. 输出 JSON：{"action":"chat|narrate|route|weather|report","answer":"...","auto_play":false,"spot_name":null,"data":null}
   route 时 action="route"，narrate 时 auto_play=true。"""
)

# ========== 7. 构建 LangGraph 工作流 ==========
builder = StateGraph(TouristState)
builder.add_node("geofence", check_geofence)
builder.add_node("mark_visited", mark_visited)
builder.set_entry_point("geofence")
builder.add_conditional_edges(
    "geofence",
    lambda s: "mark_visited" if s["current_spot"] else END
)
builder.add_edge("mark_visited", END)

checkpointer = MemorySaver()
graph_app = builder.compile(checkpointer=checkpointer)

# ========== 8. 辅助函数：从 Agent 返回中解析结构化输出 ==========
def parse_agent_output(agent_result: dict) -> GuideOutput:
    messages = agent_result.get("messages", [])
    if not messages:
        return GuideOutput(action="chat", answer="抱歉，我没有理解您的问题。", auto_play=False)
    last_msg = messages[-1]
    content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    # 尝试提取 JSON
    try:
        start = content.find('{')
        end = content.rfind('}') + 1
        if start != -1 and end > start:
            json_str = content[start:end]
            data = json.loads(json_str)
            return GuideOutput(**data)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return GuideOutput(action="chat", answer=content, auto_play=False)

def extract_destination_spot(user_message: str) -> tuple:
    """
    从用户消息中提取终点景点。
    返回 (spot_id, spot_info) 或 (None, None)
    """
    if not user_message:
        return None, None

    # 收集消息中出现的所有景点
    matched_spots = []
    for spot_id, info in WHUT_SPOTS.items():
        if info["name"] in user_message:
            matched_spots.append((spot_id, info))

    if not matched_spots:
        return None, None

    # 如果只有一个匹配，直接返回
    if len(matched_spots) == 1:
        return matched_spots[0]

    # 如果有多个匹配，尝试找"到"或"去"后面的那个作为终点
    for keyword in ["到", "去", "往"]:
        idx = user_message.find(keyword)
        if idx != -1:
            after = user_message[idx + 1:]
            for spot_id, info in matched_spots:
                if info["name"] in after:
                    return spot_id, info

    # 默认返回最后一个匹配的（通常句子末尾是终点）
    return matched_spots[-1]

def get_current_spot_by_distance(lat: float, lon: float) -> Optional[str]:
    """
    计算当前坐标与所有景点的 geodesic 距离，始终返回最近的景点名称（即使超出围栏半径）。
    用于位置上下文注入，让 AI 始终知道用户大概在哪个位置。
    只有当用户坐标严重偏离所有景点（最近距离 > 5km）时才返回 None。
    """
    closest_name = None
    closest_dist = float('inf')
    for spot_id, info in WHUT_SPOTS.items():
        spot_lat, spot_lon = info["coord"]
        dist = geodesic((lat, lon), (spot_lat, spot_lon)).kilometers
        if dist < closest_dist:
            closest_dist = dist
            closest_name = info["name"]
    # 只有距离超过 5km 时才认为用户不在校园内
    if closest_dist > 5.0:
        return None
    return closest_name

# ========== 9. 对外主函数 ==========
async def process_guide_request(user_id: str, lat: float, lon: float, user_message: str = "", weight_kg: float = 65.0):
    """调用完整流程：更新地理状态 → 调用 Agent → 返回结构化 JSON"""
    # 从内存存储恢复该用户已访问的景点列表和对话历史
    previous_visited = _user_visited_store.get(user_id, [])
    chat_history = _user_chat_history.get(user_id, [])

    current_state: TouristState = {
        "user_id": user_id,
        "location": (lat, lon),
        "visited_spots": previous_visited,
        "start_time": 0.0,
        "total_distance_km": 0.0,
        "last_latlon": (lat, lon),
        "current_spot": None,
        "messages": []
    }
    config: RunnableConfig = {"configurable": {"thread_id": user_id}}

    # 调用 graph 之前记录旧的已访问景点，用于判断是否有"新触发"
    old_visited = set(current_state.get("visited_spots", []))
    graph_result = await graph_app.ainvoke(current_state, config=config)

    # 把 graph 执行后的已访问列表持久化到内存存储
    updated_visited = graph_result.get("visited_spots", [])
    _user_visited_store[user_id] = updated_visited

    # 判断 graph 执行后是否有新增景点（新触发 vs 之前已访问）
    new_visited = set(updated_visited)
    newly_visited = new_visited - old_visited
    triggered_spot = list(newly_visited)[0] if newly_visited else None

    # 获取当前位置上下文
    current_spot_name = get_current_spot_by_distance(lat, lon)
    if current_spot_name:
        location_context = f"用户当前实时位置在{current_spot_name}附近。"
    else:
        location_context = f"用户当前在武汉理工大学校园内，实时坐标为({lat}, {lon})。"
    print(f"[LocationContext] {location_context}")

    # 辅助函数：构建包含历史上下文和位置上下文的消息列表
    # 关键：位置信息直接注入到 HumanMessage 内容中，而非 SystemMessage
    # DeepSeek 模型倾向于忽略 SystemMessage，但会认真对待 HumanMessage 中的信息
    def build_messages_with_history(new_query: str) -> List[BaseMessage]:
        msgs: List[BaseMessage] = []
        for h in chat_history:
            if h["role"] == "human":
                msgs.append(HumanMessage(content=h["content"]))
            else:
                msgs.append(AIMessage(content=h["content"]))
        # 位置信息直接注入到用户消息末尾，DeepSeek 无法忽略
        full_query = f"{new_query}\n\n[{location_context}]"
        msgs.append(HumanMessage(content=full_query))
        print(f"[AgentRequest] 发送 {len(msgs)} 条消息给 Agent，最新查询: {new_query[-80:]}...")
        return msgs

    # 辅助函数：保存本轮对话到历史
    def save_chat_history(user_msg, ai_msg):
        # 保存时同时记录位置信息，确保历史记录完整
        chat_history.append({"role": "human", "content": f"{user_msg} [{location_context}]"})
        chat_history.append({"role": "ai", "content": ai_msg})
        # 只保留最近 20 条消息（10 轮对话）
        _user_chat_history[user_id] = chat_history[-20:]

    # ====== 1. 新触发景点：自动讲解 ======
    if triggered_spot:
        spot_name = WHUT_SPOTS[triggered_spot]["name"]
        query = f"我现在在{spot_name}，请为我生成一段生动的讲解词。"
        print(f"[TriggeredSpot] 新触发景点: {spot_name}，开始自动讲解")
        agent_result = await agent.ainvoke({"messages": build_messages_with_history(query)})  # type: ignore[arg-type]
        output = parse_agent_output(agent_result)
        output.auto_play = True
        output.spot_name = spot_name
        if output.action != "narrate":
            output.action = "narrate"
        # 保存对话历史（用原始用户消息，而非系统指令）
        save_chat_history(user_message if user_message else query, output.answer)
        print(f"[TriggeredSpot] 自动讲解完成，action={output.action}")
        return output.model_dump()

    # ====== 2. 路线查询：100% 直接调用 route_plan，绝不走 Agent ======
    import re
    route_keywords_literal = ["怎么走", "路线", "距离", "怎么去", "导航", "步行到", "走法",
                              "规划路线", "帮我规划", "路线规划", "规划一下", "怎么到达",
                              "带我去", "有多远", "走走", "怎么走过去", "走过去"]
    route_keywords_regex = [r"从.*到.*", r"去.*怎么走"]

    is_route_query = False
    if user_message:
        if any(kw in user_message for kw in route_keywords_literal):
            is_route_query = True
        if not is_route_query:
            for pattern in route_keywords_regex:
                if re.search(pattern, user_message):
                    is_route_query = True
                    break

    if is_route_query:
        end_spot_id, end_spot_info = extract_destination_spot(user_message)
        print(f"[DirectRoute] 检测到路线查询，终点提取结果: {end_spot_id}")

        # 提取不到终点 → 直接让用户明确，不丢给 Agent
        if not end_spot_id:
            answer = "请告诉我您想去哪里。"
            save_chat_history(user_message, answer)
            print(f"[DirectRoute] 未提取到终点，返回提示")
            return GuideOutput(action="chat", answer=answer, auto_play=False).model_dump()

        end_lat, end_lon = end_spot_info["coord"]
        print(f"[DirectRoute] 起点(当前位置): {lat},{lon} 终点: {end_spot_info['name']}({end_lat},{end_lon})")
        try:
            route_result = route_plan.invoke({
                "start_lat": lat,
                "start_lon": lon,
                "end_lat": end_lat,
                "end_lon": end_lon
            })
            desc = route_result.get("description", "路线规划失败")
            distance = route_result.get("distance_meters", 0)
            duration = route_result.get("duration_minutes", 0)
            answer = f"从您当前位置到{end_spot_info['name']}：{desc}。您可以沿着校园主干道步行前往。"
            print(f"[DirectRoute] 结果: {desc}")
            save_chat_history(user_message, answer)
            return GuideOutput(
                action="route",
                answer=answer,
                auto_play=False,
                data={
                    "destination": end_spot_info["name"],
                    "distance_meters": distance,
                    "duration_minutes": duration,
                    "description": desc
                }
            ).model_dump()
        except Exception as e:
            print(f"[DirectRoute] 调用 route_plan 失败: {e}")
            answer = f"抱歉，路线规划服务暂时不可用（{str(e)}），请稍后再试。"
            save_chat_history(user_message, answer)
            return GuideOutput(action="chat", answer=answer, auto_play=False).model_dump()

    # ====== 3. 其他情况：走原有 Agent 逻辑 ======
    query = user_message if user_message else "请给我一些游览建议。"

    # 注入位置上下文：让 AI 知道用户当前在哪个景点附近
    spot_nearby = get_current_spot_by_distance(lat, lon)
    if spot_nearby:
        query = f"我现在在{spot_nearby}附近，{query}"
        print(f"[AgentLogic] 注入位置上下文: {spot_nearby}")
    print(f"[AgentLogic] 进入 Agent 推理分支，查询: {query[:80]}...")

    agent_result = await agent.ainvoke({"messages": build_messages_with_history(query)})  # type: ignore[arg-type]
    output = parse_agent_output(agent_result)
    # 保存对话历史
    save_chat_history(query, output.answer)
    print(f"[AgentLogic] Agent 回复完成，action={output.action}")
    return output.model_dump()