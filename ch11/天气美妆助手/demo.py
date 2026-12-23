import torch,json
import tool_register,syetemInfo_set


model = syetemInfo_set.model
tokenizer = syetemInfo_set.tokenizer
system_info = syetemInfo_set.system_info

query = syetemInfo_set.background_location + "说一下天气情况，再给我一个美妆意见。"

#ChatGLM3第一次调用判断需要从工具箱中使用哪个工具
#注意运行失败的时候需要多运行几次。
response, history = model.chat(tokenizer, query, history=[system_info])

#根据返回的工具名与参数进行工具的调用，并返回调用结果
ret = tool_register.dispatch_tool(response["name"],response["parameters"])  #这里返回的使一个字符串

# 将字符串转换为字典
ret_dict = eval(ret)
# 添加新的字段context
ret_dict['参考资料'] =  syetemInfo_set.background_knowledge

# 将更新后的字典再次转换为字符串格式
ret_dict = str(ret_dict)
response, history = model.chat(tokenizer, ret_dict, history=history)
print(response)
print("-------------------------------")
query = "那今天适合涂口红吗？"
response, history = model.chat(tokenizer, query, history=history)
print(response)










