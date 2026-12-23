import utils

context_list = []

import json
# 打开文件,r是读取,encoding是指定编码格式
with open('./dataset/train1.json', 'r', encoding='utf-8') as fp:
    # load()函数将fp(一个支持.read()的文件类对象，包含一个JSON文档)反序列化为一个Python对象
    data = json.load(fp)
    for line in data:
        line = (line["context_text"])
        context_list.append(line)


query = "小孩牙龈肿痛服用什么药"
print("----------------------------------------")
print("下面是经过文本查询的结果如下所示。")
sim_results = utils.get_top_n_sim_text(query=query,documents=context_list)
print(sim_results)
print("----------------------------------------")

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    input_variables=["query","document"],
    template="你是一名专业的医务工作者，你会认真的根据你的知识回答医学问题，认真回答{query}这个问题,你可以根据你所学习的知识以及参考对应的文献材料:{document}",
)

from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)
result = (chain.run({"query":query,"document":sim_results}))
print(result)

