# tools/route.py
import logging
from langchain.tools import tool
import requests
import os
from dotenv import load_dotenv

load_dotenv()
AMAP_API_KEY = os.getenv("AMAP_API_KEY")

logger = logging.getLogger(__name__)

@tool
def get_route(start_lng: float, start_lat: float, end_lng: float, end_lat: float) -> str:
    """
    使用高德地图 API 规划步行路线，返回距离和时间。
    参数：起点经度、纬度，终点经度、纬度。
    注意：高德 API 要求坐标顺序为 经度,纬度。
    """
    # 参数校验：纬度范围 -90~90，经度范围 -180~180
    if not (-90 <= start_lat <= 90 and -90 <= end_lat <= 90):
        return f"参数错误：纬度范围应为 -90~90，收到 start_lat={start_lat}, end_lat={end_lat}"
    if not (-180 <= start_lng <= 180 and -180 <= end_lng <= 180):
        return f"参数错误：经度范围应为 -180~180，收到 start_lng={start_lng}, end_lng={end_lng}"

    if not AMAP_API_KEY:
        return "未配置高德地图 API Key，请在 .env 中设置 AMAP_API_KEY"

    url = f"https://restapi.amap.com/v3/direction/walking?origin={start_lng},{start_lat}&destination={end_lng},{end_lat}&key={AMAP_API_KEY}"
    logger.info(f"[高德API] 请求URL: origin={start_lng},{start_lat} destination={end_lng},{end_lat}")

    try:
        resp = requests.get(url, timeout=10).json()
        logger.info(f"[高德API] 原始响应: {resp}")

        if resp.get("status") == "1" and resp.get("route", {}).get("paths"):
            path = resp["route"]["paths"][0]
            distance = int(path.get("distance", 0))
            duration = int(path.get("duration", 0))
            result = f"步行距离 {distance} 米，约 {duration // 60} 分钟"
            logger.info(f"[高德API] 路线规划成功: {result}")
            return result
        else:
            err_info = resp.get('info', '未知错误')
            logger.error(f"[高德API] 路线规划失败: {err_info}, 完整响应: {resp}")
            return f"路线规划失败：{err_info}"
    except Exception as e:
        logger.exception(f"[高德API] 调用出错")
        return f"调用高德 API 出错：{str(e)}"