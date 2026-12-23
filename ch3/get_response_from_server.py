import requests
import json

data = {"query" : "你好","history" : ""}
encoded_data = json.dumps(data)  # 对请求参数进行JSON编码

# 发送 POST 请求到 FastAPI 应用程序
response = requests.post("http://127.0.0.1:7866/chat",data=encoded_data).json()         #print(response.json())         # 打印响应内容
response_chat = response["response"];history = response["history"]
print(response_chat)