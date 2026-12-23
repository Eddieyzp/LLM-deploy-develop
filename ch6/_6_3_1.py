target_file = "./alltxt/2022-03-31__中国工商银行股份有限公司__601398__工商银行__2021年__年度报告.txt"

def get_singel_jsonFile(file_path):
    import json

    context_list = []
    # 假设txt文件的内容是这样的，每一行都是一个json对象
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

        for line in lines:
            # 将每一行的字符串转换为字典
            data = json.loads(line)

            # 提取并打印'inside'字段的值
            _line = (data.get('type') + "_" + data.get('inside'))
            context_list.append(_line)
    return context_list

context_list = get_singel_jsonFile(target_file)
context = "".join(context_list)

document = context
from langchain.docstore.document import Document  # 导入Document类
document = [Document(page_content=document, metadata={"source": target_file})]  # 创建一个Document对象，包含处理后的文档内容和来源信息

from langchain.text_splitter import RecursiveCharacterTextSplitter

chunk_size = 1280  # 定义每段字数长度
chunk_overlap = 128  # 定义重叠的字数

text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)  # 创建一个RecursiveCharacterTextSplitter对象
documents = text_splitter.split_documents(document)  # 对文档进行分块

documents = [doc.page_content for doc in documents]

"-------------------------------------------------------------------------------------"
from langchain.prompts import PromptTemplate
prompt = PromptTemplate(
    input_variables=["document","file_name"],
    template="""作为一名专业财务检索专家，现在传递给你一个一套参考文本材料{document}，你现在的工作根据参考文本材料内容，以及文本材料的文件名称{file_name}，
    设计出2个最显著涉及当前文本的问题，一步步的仔细思考，按步骤和要求完成任务。
    下面是几个要求：
    1、你所设计的问题要结合文件名称中具体的公司名称和对应的年度来设计，并要以具体的公司名称和年度开头;
    2、你所提出的问题必须要在文本材料中能找到具体的答案，如果找不到就不要设计这个问题;
    3、只需要设计出2个问题，并且一定要带有答案，这问题和答案来自于给你的文本。
    
    你在回答时，需要将问题和答案在同一个序列中生成，并且要回答对应的答案，你可以参考如下的示例：
    生成结果的少量示例如下：
    ["问：2018年国泰平安衍生产品资产是如何计算的？答：根据材料显示衍生产品资产计算方式如下。",
    "问：2020年江苏中铁的权重估值是多少？答：根据材料显示，风险权重估值为2.56。",
    "问：1997年华南之星的违约金是多少？答：根据材料显示华南之星的违约金是500元整。"]
    
    回答要求：
    你参考示例进行回复,但是格式一定要按示例格式。
    生成回答前要一步一步的思考，一定要在给你的参考文本文件中找到对应的答案并回答
    如果没有确定的答案，就不要生成问题。
    """,
)

from 第4章_Langchian知识图谱 import llm_chatglm
#这是一个用于生成的剧情梗概的LMchain
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)

document = documents[-1]

result  = (chain.run({"document":document,"file_name":target_file}))
print(result)

