# tools/attraction.py
from langchain.tools import tool
from tools.local_retriever import load_local_retriever

# 全局加载检索器（只加载一次）
_retriever = None

def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = load_local_retriever()
    return _retriever

@tool
def query_attraction(spot_name: str) -> str:
    """
    根据景点名称（如南湖图书馆、飞马广场）从知识库检索详细介绍。
    """
    retriever = get_retriever()
    docs = retriever.get_relevant_documents(spot_name)
    if not docs:
        return f"未找到关于「{spot_name}」的景点信息，请尝试更具体的名称。"
    return "\n\n".join([doc["content"] for doc in docs])