from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()
prompt = """
    小红有20个苹果，平均分给9个同学，多的她留下来，放学后她又买了5个苹果，现在她还有几个苹果。
"""

response = llm(prompt)
print(response)
print("-------------------------------------------")
