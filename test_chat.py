import requests
import json

# 接口地址改为 /api/guide
url = "http://127.0.0.1:8000/api/guide"

# 请求参数（按照 GuideRequest 模型定义）
payload = {
    "user_id": "test_user",          # 用户唯一标识
    "lat": 30.509736,                # 纬度（示例：南湖图书馆）
    "lon": 114.333502,               # 经度
    "message": "南湖图书馆有什么特色",  # 用户消息（可为空字符串）
    "weight_kg": 65.0                # 体重，用于卡路里计算
}

headers = {"Content-Type": "application/json"}

response = requests.post(url, json=payload, headers=headers)
print("状态码:", response.status_code)
print("返回内容:")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))