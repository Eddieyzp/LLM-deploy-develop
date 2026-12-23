from copy import deepcopy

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

def process_response(output, history):
    # 初始化一个空字符串content，用于存储处理后的响应内容
    content = ""
    # 对history进行深拷贝，避免修改原始聊天记录
    history = deepcopy(history)
    # 按照"<|assistant|>"标记将output分割成多个响应部分
    for response in output.split("<|assistant|>"):

        # 按照换行符"\n"将响应部分分为元数据metadata和内容content两部分
        metadata, content = response.split("\n", maxsplit=1)

        # 如果元数据部分为空（或者只包含空白字符）
        if not metadata.strip():

            # 去除内容部分的首尾空白字符
            content = content.strip()

            # 向history列表中添加新的聊天记录，角色为"assistant"，元数据和内容分别为metadata和content
            history.append({"role": "assistant", "metadata": metadata, "content": content})

            # 将内容中的"[[训练时间]]"替换为"2023年"
            content = content.replace("[[训练时间]]", "2023年")

            # 如果元数据部分不为空
        else:

            # 向history列表中添加新的聊天记录，角色为"assistant"，元数据和内容分别为metadata和content
            history.append({"role": "assistant", "metadata": metadata, "content": content})

            # 如果history中第一条记录的角色为"system"且包含"tools"关键字
            if history[0]["role"] == "system" and "tools" in history[0]:

                # 去除内容部分的首尾空白字符，并重新赋值给content
                content = "\n".join(content.split("\n")[1:-1])
                # 定义一个名为tool_call的内部函数，接收关键字参数**kwargs，并直接返回这些参数
                def tool_call(**kwargs):
                    return kwargs

                    # 通过eval函数执行内容部分表示的Python代码，获得参数parameters

                parameters = eval(content)

                # 将内容和参数存储到一个字典中，并重新赋值给content
                content = {"name": metadata.strip(), "parameters": parameters}

                # 如果history中第一条记录的角色不为"system"或不包含"tools"关键字
            else:

                # 将元数据和内容存储到一个字典中，并重新赋值给content
                content = {"name": metadata.strip(), "content": content}

                # 返回处理后的content和history
    return content, history

system_info = {"role": "system", "content": "在解决问题的过程中，你可以按需求使用下面工具箱中的工具:", "tools": tools}

from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()
model = model.eval()

history = [system_info]
query = "帮我查一下上海天气"
response, history = model.chat(tokenizer, query, history=history)

outputs = history[-1]
output =  f"""{outputs['metadata']}\n{outputs['content']}"""


response, history = process_response(output, history)

print(response)
print("----------------------")
print(history)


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