from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()



from langchain.chains import LLMChain

from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

template="你是一个有用的翻译助手，现在帮我翻译下面的文本。"
system_message_prompt = SystemMessagePromptTemplate.from_template(template)
example_human = HumanMessagePromptTemplate.from_template("Hi")
example_ai = AIMessagePromptTemplate.from_template("中文：我爱中国。英文：I love Chinses.")
human_template="{text}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)


chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, example_human, example_ai, human_message_prompt])
chain = LLMChain(llm=llm, prompt=chat_prompt)
print(chain.run("我爱chatGLM。"))
