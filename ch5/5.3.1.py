from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()


text = "9除以3等于多少"
from langchain import LLMMathChain
llm_math = LLMMathChain(llm=llm, verbose=True)
result = llm_math.run(text)
print(result)
