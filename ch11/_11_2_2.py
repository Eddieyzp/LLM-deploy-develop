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

print(tool_register._TOOL_DESCRIPTIONS)
print(tool_register._TOOL_HOOKS)

print("------------------------------")
print("_TOOL_HOOKS:")
for name, hook in tool_register._TOOL_HOOKS.items():
    print(f"{name}: {hook}")
    print("*********")