query = "2021年工商银行境内优先股工行优1的股息是多少？ "

from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["query"],
    template="""作为一名专业财务检索专家，现在传递给你一个检索信息{query}，你会一步步的仔细思考，按步骤和要求完成任务。

    1、首先你要判定查询{query}有没有时间与公司名称，如果其中没有包含时间或者公司名称，则返回：查询内容不完全，更更新查询内容。

    2、之后你只会从中抽取出时间与公司名称，不要额外内容，重新构成一句简短的语句输出。
    你要严格按照下面的格式输出，不要有额外内容。
    在满足要求后，按如下输出。
    输入： '帮我查一下2020年长安汽车的营业收入是多少'    输出： '(时间:2020年,目标:长安汽车)'。
    输入： '找一下三峡水利2008年的上交税款'    输出： '(时间:2008年,目标:三峡水利)'。
    输入： '米哈游2010年的分红比率是多少'    输出： '(时间:2010年,目标:米哈游)'。

    3、最后你要验证输出结果，结果只时间与公司名称，回复中不要带有输入的内容。
    """,
)

from 第4章_Langchian知识图谱 import llm_chatglm
#这是一个用于生成的剧情梗概的LMchain
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain

chain = LLMChain(llm=llm, prompt=prompt)
new_query = (chain.run({"query": query}))
print(new_query)

"-----------------------------------------------------------"
import util_tools
file_names = util_tools.find_txt_files("./alltxt")
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi(file_names)

# 使用 BM25 模型查找最相似的文本
scores = bm25.get_scores(new_query)
import numpy as np
most_similar_index = np.where(scores == max(scores))[0][0]#scores.index(max(scores))
most_similar_text = file_names[most_similar_index]

print(f"Query: {query}")
print(f"Most similar text: {most_similar_text}")
