from utils import util_tools,get_model

model,tokenizer = get_model.model,get_model.tokenizer

from utils import tool_register
tools = tool_register.get_tools()
system_info = {"role": "system","content": "你是一名专业的会计，首先需要在本地数据库中查询stock_data，不要联网。你可以尝试使用工具箱tools中的工具函数在本地查询。", "tools": tools}

query = "帮我查询'柳药集团'在'2019年'的财务数据"
response, history = model.chat(tokenizer, query, history=[system_info])
print(response)

tool_name = response["name"]
tool_parameters = response["parameters"]

ret = tool_register.dispatch_tool(tool_name,tool_parameters)  #这里返回的使一个字符串
ret_dict = eval(ret)
print(ret_dict)
print("-------------------------------------------------------------------")
ret_dict = str(ret_dict)
response, history = model.chat(tokenizer, ret_dict, history=history)
print(response)
print("-------------------------------------------------------------------")
query = "再帮我计算一下速动比率是多少，你可以使用如下金融工具：速动比率 = (流动资产合计 - 存货)/流动负债合计,你要一步一步的计算。"
response, history = model.chat(tokenizer, query, history=history)
print(response)
