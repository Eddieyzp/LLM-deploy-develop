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

"-------------------------------------------------------------------"
#这是一个用于生成的剧情评判的LMchain
llm = llm_chatglm.ChatGLM()
template = """
你是《扬子晚报》的戏剧评论家。根据戏剧的梗概，你的工作是为该剧写一篇评论。

戏剧梗概：{synopsis}
戏剧评论家对上述剧本的评论：
"""
prompt_template = PromptTemplate(input_variables=["synopsis"], template=template)
review_chain = LLMChain(llm=llm, prompt=prompt_template, output_key="review")
"-------------------------------------------------------------------"
llm = llm_chatglm.ChatGLM()
template = """
你是一家戏剧公司的社交媒体经理。给定剧本的标题、故事发生的时代和地点、剧本的概要以及对剧本的评论，你的工作就是为该剧写一篇社交媒体帖子。

这里有一些关于演出时间和地点的背景资料：
上映时间: {time}
上映地点: {location}

剧作家创作的剧情梗概：{synopsis}
戏剧评论家对上述剧本的评论：：{review}
"""
prompt_template = PromptTemplate(input_variables=["synopsis", "review", "time", "location"], template=template)
social_chain = LLMChain(llm=llm, prompt=prompt_template, output_key="social_post_text")

from langchain.chains import SequentialChain
from langchain.memory import SimpleMemory

overall_chain = SequentialChain(
    memory=SimpleMemory(memories={"time": "8月15日晚上8点整", "location": "上海大剧院"}),
    chains=[synopsis_chain, review_chain, social_chain],
    input_variables=["title"],
    output_variables=["social_post_text"],
    verbose=True)

social_post_text = overall_chain({"title": title})
print(social_post_text)
