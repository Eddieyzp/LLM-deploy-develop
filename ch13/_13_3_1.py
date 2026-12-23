import json

from utils import get_model

model,tokenizer = get_model.model,get_model.tokenizer

system_info = {"role": "system","content": "你是一名专业的文本实体抽取专家，不要访问外部资源,也不要解释，也不要写代码。你只从给你句子中抽取实体信息，并不做回答。抽取的实体以json格式输出,格式为'{名称 : ' ' , 年份 = 'XXXX年',}'。只抽取对应的实体并以json输出，只输出json，不要做多描述。 "}

prompt = "抽取下面句子中实体的信息，并以json形式输出，不要做描述和回答。"

query = prompt + "帮我查询柳药集团在2019年的财务数据"
response, history = model.chat(tokenizer, query, history=[system_info])

response = json.loads(response)
company_short_name = (response["名称"])
report_year = (response["年份"])

print(company_short_name,report_year)

import pandas as pd
financial_reports_dataset_path = "./financial_reports.csv"
data = pd.read_csv(financial_reports_dataset_path)

# 设置条件：公司名称为"柳药集团"且报告年份为"2019年"
condition = (data['company_short_name'] == company_short_name) & (data['report_year'] == report_year)
# 选择满足条件的行
filtered_data = data[condition]
# 输出满足条件的行




