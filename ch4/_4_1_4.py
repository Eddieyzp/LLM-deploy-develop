from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    input_variables=["location","street"],
    template="作为一名专业的旅游顾问，简单的说一下{location}有什么好玩的景点,特别是在{street}？只要说一个就可以。",
)

from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)
print(chain.run({"location":"南京","street":"新街口"}))


from langchain.prompts import PromptTemplate,FewShotPromptTemplate
examples = [{"输入": "高兴", "输出": "悲伤"},{"输入": "高大", "输出": "低矮"}]
example_prompt = PromptTemplate(
    input_variables=["输入", "输出"],
    template="\n输入: {输入}\n输出: {输出}\n",
)
print(example_prompt)

# 最后我们创建一个短语prompt模板对象
few_shot_prompt = FewShotPromptTemplate(
    #这些是我们要插入到prompt中的示例
    examples=examples,
    #将示例插入prompt时，格式化示例的方式。
    example_prompt=example_prompt,
    #输入变量是用户直接输入的变量
    input_variables=["input"],
    #前缀变量
    prefix="给出每个输入词语的反义词",
    #后缀变量
    suffix="输入: {input}\n输出:",
    #用来连接前缀、示例和后缀的字符串。
    example_separator="\n",
)

print(few_shot_prompt.format(input="快乐"))

chain = LLMChain(llm=llm, prompt=few_shot_prompt)
print("下面输出结果:")
print(chain.run("痛苦"))
print(chain.run("美丽"))
