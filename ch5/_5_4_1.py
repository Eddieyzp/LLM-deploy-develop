from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

# 从 langchain.prompts 导入所需的 Prompt 类
from langchain.prompts import (
    ChatPromptTemplate,  # 用于构建聊天模板的类
    MessagesPlaceholder,  # 用于在模板中插入消息占位的类
    SystemMessagePromptTemplate,  # 用于构建系统消息模板的类
    HumanMessagePromptTemplate  # 用于构建人类消息模板的类
)

# 从 langchain.chains 导入 ConversationChain 类，用于构建对话链
from langchain.chains import ConversationChain
# 从 langchain.memory 导入 ConversationBufferMemory 类，用于存储对话的内存
from langchain.memory import ConversationBufferMemory

# 创建一个聊天提示模板，包括系统消息、历史消息占位符和人类消息输入
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "你是一个最强大的人工智能程序，可以知无不答，但是你不懂的东西会直接回答不知道。"),
    MessagesPlaceholder(variable_name="history"),  # 历史消息占位符
    HumanMessagePromptTemplate.from_template("{input}")  # 人类消息输入模板
])

# 创建一个用于存储对话的内存实例，并设置 return_messages=True 以返回消息内容
memory = ConversationBufferMemory(return_messages=True)
print("memory:", memory.chat_memory)  # 打印初始内存状态

# 使用内存、提示模板和 LLM 模型创建一个对话链实例
conversation = ConversationChain(memory=memory, prompt=prompt, llm=llm)

# 使用 "你好" 作为输入，预测对话链的下一个响应
response = conversation.predict(input="你好")
print(response)  # 打印响应内容

# 使用 "介绍下你自己。" 作为输入，再次预测对话链的下一个响应
response = conversation.predict(input="介绍下你自己。")
print(response)  # 打印响应内容

print("memory:", memory.chat_memory)  # 打印更新后的内存状态，包括对话历史记录

