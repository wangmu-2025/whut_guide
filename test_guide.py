import requests
import json

url = "http://127.0.0.1:8000/api/guide"

payload = {
    "user_id": "test_user",
    "lat": 30.509736,
    "lon": 114.333502,
    "message": "南湖图书馆有什么特色",
    "weight_kg": 65.0
}

headers = {"Content-Type": "application/json"}

response = requests.post(url, json=payload, headers=headers)
print("状态码:", response.status_code)
print("返回内容:")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))