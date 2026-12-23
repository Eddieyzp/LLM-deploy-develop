from langchain.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    SystemMessagePromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.schema import (
    AIMessage,
    HumanMessage,
    SystemMessage
)

template="You are a helpful assistant that translates {input_language} to {output_language}."
system_message_prompt = SystemMessagePromptTemplate.from_template(template)
human_template="{text}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt, human_message_prompt])

#通过格式化的方法完成提示模板的构建
output = chat_prompt.format(input_language="English", output_language="chinese", text="I love ChatGLM.")
print(output)

message = chat_prompt.format_prompt(input_language="English", output_language="chinese", text="I love ChatGLM.").to_messages()
print(message)

print(chat_prompt.format_prompt(input_language="English", output_language="French", text="I love ChatGLM.").to_messages()
 )

