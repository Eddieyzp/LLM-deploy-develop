import json

from utils import util_tools,get_model
from collections import defaultdict




def get_financial_report(file_path ="./alltxt/2020-04-23__广西柳药集团股份有限公司__603368__柳药集团__2019年__年度报告.txt",context_type = "excel",history = [],model = None,tokenizer = None):
    """
    这里是获取到财报（Financial report）数据的函数，
    file_path是财报地址
    context_type是获取的财报数据中的数据来源，当来源来自于文本描述时，context_type = "text"
    context_type来源来自于财报中的表格时，context_type = "excel"
    """
    context_list = util_tools.get_singel_jsonFile(file_path)
    targer_dict = defaultdict(list)
    target_field = ["基本每股收益","流动资产合计",'流动负债合计',"财务费用",'存货']

    for line in context_list:
        for field in target_field:
            try:
                if field in line:
                    if str(line).startswith(context_type):
                        targer_dict[field].append(line)
            except:
                pass

    result_dict = {}
    for field in target_field:
        doc = (targer_dict[field])
        prompt = f"根据提供的文本内容：'{doc}',请回答精确的'{field}'是多少，文本内容有干扰项，请严格比对。只要回答对应的具体数字内容,不要对数据进行处理。如果没有答案则回答数字'-100'。"
        response, history = model.chat(tokenizer,prompt, history=history)

        number = util_tools.merge_numbers(response)
        result_dict[field] = number
    return result_dict


if __name__ == '__main__':
    model, tokenizer = get_model.model, get_model.tokenizer
    system_info = {"role": "system","content": "你是一名专业的价值投资者，你的任务是认真阅读给你的财报，并根据要求对其中的数据进行抽取，要严格比对给你的字段，不要凭空猜测。"}
    _, history = model.chat(tokenizer, "", history=[system_info])
    result_dict = get_financial_report(history=history,model=model,tokenizer = tokenizer)
    print(result_dict)








