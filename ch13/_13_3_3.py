from utils import get_model
model,tokenizer = get_model.model,get_model.tokenizer

system_info = {"role": "system","content": "你是一名专业的会计和程序员，输入给你的查询语句，请提出对应的实体信息，并将查询语句转化成SQL语句的形式输出，格式为'select financial_table where ...... and report_year = 'XXXX年''。不要输出描述和解释，只要输出SQL语句。"}

query = "帮我查询柳药集团在2019年的财务数据"
response, history = model.chat(tokenizer, query, history=[system_info])

print(response)




