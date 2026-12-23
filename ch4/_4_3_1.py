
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
document = context[:496]	#认为缩减了文本长度



from langchain.indexes import GraphIndexCreator

from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()

index_creator = GraphIndexCreator(llm=llm)

graph = index_creator.from_text(document)
print(graph.get_triples())


#knowledeg_graph是某次抽取的结果，为了简化起见作者直接使用knowledeg_graph进行下一步的智能问答
knowledeg_graph = [('中国工商银行股份有限公司（股票代码：601398）', '1984年1月1日', '成立'), ('中国工商银行股份有限公司（股票代码：601398）', '2005年10月28日', '改制'), ('中国工商银行股份有限公司（股票代码：601398）', '2006年10月27日', '上市')]








