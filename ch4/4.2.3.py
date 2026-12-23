from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    input_variables=["query","document"],
    template="你是一名专业的医务工我们，你会认真的根据你的知识回答医学问题，认真回答{query}这个问题，你可以根据你所学习的知识以及参考对应的文献材料：{document}",
)
print(prompt)
