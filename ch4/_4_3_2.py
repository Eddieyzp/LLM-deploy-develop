knowledeg_graph = [('中国工商银行股份有限公司（股票代码：601398）', '1984年1月1日', '成立'), ('中国工商银行股份有限公司（股票代码：601398）', '2005年10月28日', '改制'), ('中国工商银行股份有限公司（股票代码：601398）', '2006年10月27日', '上市')]


from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    input_variables=["query","document"],
    template="你是一名专业的财务工作者，你会认真的根据你的知识回答问题，认真回答{query}这个问题,你可以根据你所学习的知识以及参考对应的文献材料:{document}",
)

query = "工商银行哪一年改制的"

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)
result = (chain.run({"query":query,"document":knowledeg_graph}))
print(result)







