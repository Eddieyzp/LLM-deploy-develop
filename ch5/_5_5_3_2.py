from 第4章_Langchian知识图谱 import llm_chatglm
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

title = "教学楼奇遇记"

#这是一个用于生成的剧情梗概的LMchain
llm = llm_chatglm.ChatGLM()
template = """
你是个剧作家。给定剧名，你的工作就是为这个剧名写一个剧情梗概。

Title:{title}
剧作家：这是上述剧本的剧情梗概：
"""
prompt_template = PromptTemplate(input_variables=["title"], template=template)
synopsis_chain = LLMChain(llm=llm, prompt=prompt_template, output_key="synopsis")

"--------------------------------------------------------------------------------------------------"
#这是一个用于生成的剧情评判的LMchain
llm = llm_chatglm.ChatGLM()
template = """
你是《扬子晚报》的戏剧评论家。根据戏剧的梗概，你的工作是为该剧写一篇评论。

戏剧梗概：{synopsis}
戏剧评论家对上述剧本的评论：
"""
prompt_template = PromptTemplate(input_variables=["synopsis"], template=template)
review_chain = LLMChain(llm=llm, prompt=prompt_template, output_key="review")

from langchain.chains import SequentialChain

overall_chain = SequentialChain(
    chains=[synopsis_chain, review_chain],
    input_variables=[ "title"],
    # 这里需要设置多个输出
    output_variables=["synopsis", "review"],
    verbose=True)

review = overall_chain({"title" : title})
print(review)

