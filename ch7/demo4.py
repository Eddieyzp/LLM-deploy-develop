from langchain import PromptTemplate, FewShotPromptTemplate

# 首先，创建 few shot examples 列表。
examples = [
    {"word": "happy", "antonym": "sad"},
    {"word": "tall", "antonym": "short"},
]

# 接下来，我们指定模板以格式化我们提供的例子。
# 我们使用 PromptTemplate 类进行此操作。
example_formatter_template = """
Word: {word}
Antonym: {antonym}\n
"""
example_prompt = PromptTemplate(
    input_variables=["word", "antonym"],
    template=example_formatter_template,
)

# 最后，我们创建 FewShotPromptTemplate 对象。
few_shot_prompt = FewShotPromptTemplate(
    # 这些是我们要插入 prompt 的例子。
    examples=examples,
    # 插入 prompt 时如何将它们格式化。
    example_prompt=example_prompt,
    # 前缀是在 prompt 中出现在例子之前的某个文本。
    # 通常，它由说明组成。
    prefix="Give the antonym of every input",
    # 后缀是同样会出现在 prompt 中例子之后的某个文本。
    # 通常，它是用户输入的地方。
    suffix="Word: {input}\nAntonym:",
    # input_variables 是总提示希望的变量。
    input_variables=["input"],
    # example_separator 是我们将前缀、示例和后缀连接在一起的字符串。
    example_separator="\n\n",
)

# 我们现在可以使用 format 方法来生成 prompt。
prompt = (few_shot_prompt.format(input="big"))

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

response = llm(prompt)
print(response)