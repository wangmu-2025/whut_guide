from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
from core.graph import ask_agent               # 简化版 Agent（纯文本）
from core.graph_structured import process_guide_request   # 新版结构化 Agent

app = FastAPI(
    title="武汉理工大学校园导游助手",
    description="为校友、考生及家长提供智能导游服务",
    version="2.0.0"
)

# ========== 请求/响应模型 ==========
class ChatRequest(BaseModel):
    thread_id: str
    message: str

class ChatResponse(BaseModel):
    answer: str

class HealthResponse(BaseModel):
    status: str
    version: str

# 新增：用于 /api/guide 的请求模型
class GuideRequest(BaseModel):
    user_id: str
    lat: float
    lon: float
    message: str = ""
    weight_kg: float = 65.0

# ========== 内存会话存储（简化版用） ==========
sessions: Dict[str, List] = {}

# ========== API 路由 ==========
@app.get("/", response_model=HealthResponse)
async def root():
    return HealthResponse(status="ok", version="2.0.0")

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", version="2.0.0")

# 原有简化版纯文本对话接口（保持兼容）
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    thread = req.thread_id
    if not thread:
        raise HTTPException(status_code=400, detail="thread_id 不能为空")
    if thread not in sessions:
        sessions[thread] = []
    try:
        answer, new_history = ask_agent(req.message, sessions[thread])
        sessions[thread] = new_history
        return ChatResponse(answer=answer)
    except Exception as e:
        print(f"Agent 调用失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"导游服务暂时不可用: {str(e)}")

# 新增：结构化输出接口（支持地理围栏、自动讲解、JSON 输出）
@app.post("/api/guide")
async def guide_endpoint(req: GuideRequest):
    try:
        result = await process_guide_request(
            user_id=req.user_id,
            lat=req.lat,
            lon=req.lon,
            user_message=req.message,
            weight_kg=req.weight_kg
        )
        return result
    except Exception as e:
        print(f"Guide 接口调用失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"导游服务暂时不可用: {str(e)}")

# 可选：清除会话（用于测试）
@app.delete("/api/session/{thread_id}")
async def clear_session(thread_id: str):
    if thread_id in sessions:
        del sessions[thread_id]
        return {"status": "cleared"}
    return {"status": "not_found"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)