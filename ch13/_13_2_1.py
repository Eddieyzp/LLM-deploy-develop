import json

from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = snapshot_download("ZhipuAI/chatglm3-6b-32k", revision = "v1.0.0",cache_dir = "../chatglm3-6b-32k")
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()
model = model.eval()


import torch
from utils import util_tools
from collections import defaultdict

file_path = "./alltxt/2020-04-23__广西柳药集团股份有限公司__603368__柳药集团__2019年__年度报告.txt"

context_list = util_tools.get_singel_jsonFile(file_path)
targer_dict = defaultdict(list)
target_field = ["基本每股收益","流动资产合计",'流动负债合计',"财务费用",'存货']

context_type = "excel"
for line in context_list:
    for field in target_field:
        try:
            if field in line:
                if str(line).startswith(context_type):
                    targer_dict[field].append(line)
        except:
            pass

for field in target_field:
    doc = (targer_dict[field])
    prompt = f"作为一个财务专家，根据提供的文本内容：'{doc}',请回答精确的'{field}'是多少，文本内容有干扰项，请严格比对。只要回答对应的具体数字内容,不要对数据进行处理，如果有单位就将单位转化。"
    response, history = model.chat(tokenizer,prompt, history=[])

    number = util_tools.merge_numbers(response)
    print(field,number)
    print("---------------------------------")


