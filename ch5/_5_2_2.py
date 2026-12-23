
from langchain.prompts import PromptTemplate
from langchain.prompts import FewShotPromptTemplate

# 创建一个包含中英文对照示例的列表
examples = [
    {"中文": "你好", "English": "hello"},
    {"中文": "你好吗", "English": "How are you"},
    {"中文": "好久不见", "English": "Long time no see"},
]

# 创建一个 PromptTemplate 对象，用于格式化输入输出变量的提示模板
example_prompt = PromptTemplate(
    input_variables=["中文", "English"],  # 输入变量为中文和英文
    template="Input: {中文}\nOutput: {English}",  # 模板格式为“输入：中文\n输出：英文”
)


from langchain.prompts import  NGramOverlapExampleSelector  # 创建一个 NGramOverlapExampleSelector 对象，用于基于 n-gram 重叠得分选择示例

example_selector = NGramOverlapExampleSelector(
    examples=examples,  # 可供选择的示例列表
    example_prompt=example_prompt,  # 用于格式化示例的 PromptTemplate 对象
    threshold=-1.0,  # 设置阈值为 -1.0
    # 对于负阈值：选择器按 n-gram 重叠得分对示例进行排序，并不排除任何示例。
    # 对于大于 1.0 的阈值：选择器排除所有示例，并返回一个空列表。
    # 对于等于 0.0 的阈值：选择器按 n-gram 重叠得分对示例进行排序，并排除与输入没有 n-gram 重叠的示例。
)

# 创建一个 FewShotPromptTemplate 对象，用于构建动态提示模板
dynamic_prompt = FewShotPromptTemplate(
    example_selector=example_selector,  # 提供 ExampleSelector 而不是示例列表
    example_prompt=example_prompt,  # 用于格式化示例的 PromptTemplate 对象
    prefix="作为一个专业翻译，请翻译下面的文本内容",  # 提示的前缀文本
    suffix="Input: {text}\nOutput:",  # 提示的后缀文本，包含输入变量的占位符
    input_variables=["text"],  # 输入变量列表，用于在运行时替换占位符
)

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain

chain = LLMChain(llm=llm, prompt=dynamic_prompt)
print(chain.run("我爱chatGLM"))
