import tool_register
from typing import get_origin, Annotated

@tool_register.register_tool
def get_customer_weather(location:Annotated[str, "设定的待查询城市的名称", True] = ""):
    """ 自己编写的天气查询函数"""

    if location == "ShangHai":
        return 23.0
    elif location == "NewYork":
        return 25.0
    else:
        return "未查询相关内容"


from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()
model = model.eval()


#获取注册后的全部工具，并以json的形式返回
tools = tool_register.get_tools()

#拼装系统信息
system_info = {"role": "system", "content": "在解决问题的过程中，你可以按需求使用下面工具箱中的工具:", "tools": tools}

_, history = model.chat(tokenizer, "", history=[system_info])
print(_)
print("------------------------------------")
print(history)
print("------------------------------------")
#输入查询命令
query = "帮我查询ShangHai的天气,使用自定义的天气函数"

#ChatGLM3第一次调用判断需要从工具箱中使用哪个工具
response, history = model.chat(tokenizer, query, history=history)

#根据返回的工具名与参数进行工具的调用，并返回调用结果
ret = tool_register.dispatch_tool(response["name"],response["parameters"])

#将工具调用结果传递大模型，合并结果后模型给出结果。
response, history = model.chat(tokenizer, str(ret), history=history)

#打印最终的结论
print(response)




