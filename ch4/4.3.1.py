import json
file_name = "工商银行2021年度报告.txt"
with open(file_name, encoding="utf-8") as f:
    financial_report = f.read()
financial_report = financial_report.strip().split("\n")
context = ""
for line in financial_report:
    line = json.loads(line)
    if line["type"] == "text":
        try:
            con = line["inside"]
            context += con
        except:
            pass
document = context[:480]		#人为缩减了文本长度

from langchain.indexes import GraphIndexCreator

from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()

index_creator = GraphIndexCreator(llm=llm)

graph = index_creator.from_text(document)
print(graph.get_triples())



