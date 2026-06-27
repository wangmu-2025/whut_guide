import requests
import json

url = "http://127.0.0.1:8000/api/chat"
payload = {
    "thread_id": "test",
    "message": "从南湖图书馆到鉴湖怎么走"
}

resp = requests.post(url, json=payload)
print("状态码:", resp.status_code)
if resp.status_code == 200:
    answer = resp.json().get("answer", "")
    print("回答:", answer)
else:
    print("错误:", resp.text)