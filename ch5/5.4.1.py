from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.chains import ConversationChain
conversation = ConversationChain(llm=llm, verbose=True)

output = conversation.predict(input="你好！")
print(output)

output = conversation.predict(input="南京是哪里的省会？")
print(output)

output = conversation.predict(input="那里有什么好玩的地方，简单的说一个就好。")
print(output)
