from 第4章 import llm_chatglm

llm = llm_chatglm.ChatGLM()

text = """
下面是一些计算题，检验一下对错：
• 1 + 2 = 3
• 2 * 3 = 7
• 5/2 = 2.5
"""
from langchain.chains import LLMSummarizationCheckerChain
checker_chain = LLMSummarizationCheckerChain.from_llm(llm, verbose=True, max_checks=2)
result = checker_chain.run(text)
print(result)
