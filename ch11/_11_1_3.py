tools = [
    {
        "name": "get_stock",
        "description": "追踪指定股票的实时价格",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "description": "需要追踪的股票代码"
                }
            },
            "required": ['symbol']
        }
    },
    {
        "name": "get_weather",
        "description": "根据城市获取当前天气",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "description": "城市名称 e.g. NewYork，ShangHai"
                }
            },
            "required": ['location']
        }
    }
]

system_info = {"role": "system", "content": "在解决问题的过程中，你可以按需求使用下面工具箱中的工具:", "tools": tools}

from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()
model = model.eval()

history = [system_info]
query = "帮我查一下上海天气"
response, history = model.chat(tokenizer, query, history=history)
print("response:",response)
print("------------------------------")
print("history:",history)


def get_weather(location = ""):
    "读者可以编写对应的天气查询API，这里作者仅仅作演示"
    if location == "ShangHai":
        return 23.0
    elif location == "NewYork":
        return 25.0
    else:
        return "未查询相关内容"

tool_call = response["name"]
parameters = response["parameters"]["location"]
code = f"{tool_call}('{parameters}')"
result = eval(code) #这里是根据自定义的函数进行计算
print("------------------------------")
_response, _history = model.chat(tokenizer, str(result), history=history, role="observation")  #这里 role="observation" 表示输入的是工具调用的返回值而不是用户输入，不能省略。
print(_response)