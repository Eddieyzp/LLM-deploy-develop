from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain

from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

# template="你是一个专业的翻译助手，现在需要将 {input_language} 翻译为 {output_language}。"
# system_message_prompt = SystemMessagePromptTemplate.from_template(template)
# human_template="{text}"
# human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)
#
# chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])
#
# chain = LLMChain(llm=llm, prompt=chat_prompt)
#
# print(chain.run({"input_language":"中文", "output_language":"French", "text":"我爱chatGLM！"}))
# print(chain.run({"input_language":"中文", "output_language":"English", "text":"我爱chatGLM！"}))
# print(chain.run({"input_language":"中文", "output_language":"阿拉伯语", "text":"我爱chatGLM！"}))


from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    template="你是一个专业的翻译助手，现在需要将 {input_language} 翻译为 {output_language}。",
    input_variables=["input_language", "output_language"],
)
system_message_prompt = SystemMessagePromptTemplate(prompt=prompt)
human_template="{text}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

chain = LLMChain(llm=llm, prompt=chat_prompt)
print(chain.run({"input_language":"中文", "output_language":"French", "text":"我爱chatGLM！"}))
