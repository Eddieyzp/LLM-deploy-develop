
from langchain.prompts import PromptTemplate
from langchain.prompts import FewShotPromptTemplate
from langchain.prompts import LengthBasedExampleSelector

# 创建一个包含中英对照样本的列表。
examples = [
    {"中文": "你好", "English": "hello"},
    {"中文": "你好吗", "English": "How are you"},
    {"中文": "好久不见", "English": "Long time no see"},
]

# 创建一个提示模板，用于格式化输入和输出。
example_prompt = PromptTemplate(
    input_variables=["中文", "English"],  # 输入变量包括中文和英文。
    template="Input: {中文}\nOutput: {English}",  # 使用模板格式化输入和输出。
)

# 创建一个基于长度的样本选择器，用于从样本列表中选择合适长度的样本。
example_selector = LengthBasedExampleSelector(
    examples=examples,  # 可供选择的样本列表。
    example_prompt=example_prompt,  # 用于格式化样本的提示模板。
    max_length=25,  # 格式化后样本的最大长度。长度通过下面的get_text_length函数测量。
    # get_text_length: Callable[[str], int] = lambda x: len(re.split("\n| ", x))  # 用于获取字符串长度的函数，用于确定要包含的样本。
)

# 创建一个基于少量样本的提示模板，用于动态生成提示。
dynamic_prompt = FewShotPromptTemplate(
    example_selector=example_selector,  # 提供一个样本选择器而不是直接的样本。
    example_prompt=example_prompt,  # 用于格式化样本的提示模板。
    prefix="作为一个专业翻译，请翻译下面的文本内容",  # 提示的前缀。
    suffix="Input: {text}\nOutput:",  # 提示的后缀。
    input_variables=["text"],  # 输入变量为待翻译的文本。
)

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

# 从langchain.chains模块导入LLMChain类，用于创建语言模型链。
from langchain.chains import LLMChain

# 创建一个语言模型链实例，将智能体和动态提示模板关联起来。
chain = LLMChain(llm=llm, prompt=dynamic_prompt)
# 运行语言模型链，并打印输出结果。输入文本为"我爱chatGLM"。
print(chain.run("我爱chatGLM"))
