from langchain.tools import tool
import requests

@tool
def get_weather(city: str = "武汉") -> str:
    """
    获取武汉市当前天气情况，用于建议穿衣、带伞。
    参数 city 可以忽略，固定返回武汉天气。
    """
    # 使用 Open-Meteo 免费天气 API（不需要 key），武汉理工南湖校区坐标
    lat, lon = 30.5164, 114.3570
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true&timezone=Asia/Shanghai"
    try:
        resp = requests.get(url, timeout=10).json()
        w = resp["current_weather"]
        temp = w["temperature"]
        weather_code = w["weathercode"]
        # 简单转换天气代码
        weather_desc = {0: "晴", 1: "多云", 2: "局部多云", 3: "阴天", 45: "雾", 51: "小雨", 61: "雨"}.get(weather_code, "未知")
        return f"武汉当前天气：{weather_desc}，温度 {temp}℃，风速 {w['windspeed']} km/h"
    except Exception as e:
        return f"获取天气失败：{str(e)}"