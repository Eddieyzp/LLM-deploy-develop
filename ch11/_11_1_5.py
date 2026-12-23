import tool_register
from typing import get_origin, Annotated

@tool_register.register_tool
def get_weather(location:Annotated[str, 'The name of the city to be queried', True] = ""):
    "......"
    ret = 23
    return str(ret)

