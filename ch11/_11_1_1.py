def get_weather(location = ""):
    "读者可以编写对应的天气查询API，这里作者仅仅作演示"
    if location == "ShangHai":
        return 23.0
    elif location == "NewYork":
        return 25.0
    else:
        return "未查询相关内容"

location = "ShangHai"
result = eval(f"get_weather(location='{location}')")	#使用eval调用字符串名称对应的函数
print("查询到的结果是：", result)

print(eval("1+2"))