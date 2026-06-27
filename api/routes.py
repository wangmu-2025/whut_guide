from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
from core.graph import ask_agent

router = APIRouter()

# 简单的内存存储会话历史（生产环境请改用 Redis 或数据库）
sessions: Dict[str, List] = {}

class ChatRequest(BaseModel):
    thread_id: str   # 用户唯一标识，例如 openid
    message: str

class ChatResponse(BaseModel):
    answer: str

@router.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    thread = req.thread_id
    if thread not in sessions:
        sessions[thread] = []
    answer, new_history = ask_agent(req.message, sessions[thread])
    sessions[thread] = new_history
    return ChatResponse(answer=answer)

@router.get("/api/health")
async def health():
    return {"status": "ok"}