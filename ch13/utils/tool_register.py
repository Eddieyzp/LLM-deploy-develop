import inspect
import traceback
from copy import deepcopy
from pprint import pformat
from types import GenericAlias
from typing import get_origin, Annotated

_TOOL_HOOKS = {}
_TOOL_DESCRIPTIONS = {}


def register_tool(func: callable):
    tool_name = func.__name__
    tool_description = inspect.getdoc(func).strip()
    python_params = inspect.signature(func).parameters
    tool_params = []
    for name, param in python_params.items():
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            raise TypeError(f"Parameter `{name}` missing type annotation")
        if get_origin(annotation) != Annotated:
            raise TypeError(f"Annotation type for `{name}` must be typing.Annotated")

        typ, (description, required) = annotation.__origin__, annotation.__metadata__
        typ: str = str(typ) if isinstance(typ, GenericAlias) else typ.__name__
        if not isinstance(description, str):
            raise TypeError(f"Description for `{name}` must be a string")
        if not isinstance(required, bool):
            raise TypeError(f"Required for `{name}` must be a bool")

        tool_params.append({
            "name": name,
            "description": description,
            "type": typ,
            "required": required
        })
    tool_def = {
        "name": tool_name,
        "description": tool_description,
        "params": tool_params
    }

    print("[registered tool] " + pformat(tool_def))
    _TOOL_HOOKS[tool_name] = func
    _TOOL_DESCRIPTIONS[tool_name] = tool_def

    return func


def dispatch_tool(tool_name: str, tool_params: dict) -> str:
    if tool_name not in _TOOL_HOOKS:
        return f"Tool `{tool_name}` not found. Please use a provided tool."
    tool_call = _TOOL_HOOKS[tool_name]
    try:
        ret = tool_call(**tool_params)
    except:
        ret = traceback.format_exc()
    return str(ret)


def get_tools() -> dict:
    return deepcopy(_TOOL_DESCRIPTIONS)


# Tool Definitions

from typing import get_origin, Annotated
import pandas as pd


financial_reports_dataset_path = "C:/Users/xiaohua/Desktop/从零开始的大模型Agent实战-基于Pytorch与会用工具的ChatGLM3/第十三章/financial_reports.csv"
data = pd.read_csv(financial_reports_dataset_path)

filtered_data = data[(data["report_year"] == "2019年")]
filtered_data = data[(data["report_year"] == "2019年") & data['company_short_name'] == "柳药集团"]

@register_tool
def get_stock_data(
        company_short_name: Annotated[str, '这里是股票简称，股票名称，company_short_name', True],
        report_year: Annotated[str, '这里是报告年份，report_year', True],
) -> int:
    """
    本地数据库中查询stock_data的工具函数

    根据'股票简称'与'报告年份'获取对应的财务数据
    Obtain corresponding financial data based on the 'company_short_name' and 'report_year'

    获取财务数据，对应于股票简称以及报告年份
    Get financial data for 'company_short_name' and 'report_year'
    """
    #下面路经可以改成自定义的路经

    financial_reports_dataset_path = "C:/Users/xiaohua/Desktop/从零开始的大模型Agent实战-基于Pytorch与会用工具的ChatGLM3/第十三章/financial_reports.csv"
    data = pd.read_csv(financial_reports_dataset_path)

    if "年" not  in report_year:
        report_year += "年"

    filtered_data = data[(data["company_short_name"] == company_short_name) & (data["report_year"] == report_year)]
    json_result = filtered_data.to_json(orient='records')
    return json_result


if __name__ == "__main__":
    print(dispatch_tool("get_stock_data", {"company_short_name": "柳药集团","report_year" : "2019年"}))
    print(get_tools())
    #get_single_data(company_short_name = "柳药集团",report_year = "2019年")
