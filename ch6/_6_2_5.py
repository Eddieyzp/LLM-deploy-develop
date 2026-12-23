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

"----------------------------------------------------------------------------------------"
documents = [doc.page_content for doc in documents]

from rank_bm25 import BM25Okapi
bm25 = BM25Okapi(documents)

query = "2021年工商银行境内优先股工行优1的股息是多少？ "
#使用 BM25 模型查找最相似的文本
scores = bm25.get_scores(query)
import numpy as np
most_similar_index = np.where(scores == max(scores))[0][0]#scores.index(max(scores))
most_similar_text = documents[most_similar_index]

print(f"Query: {query}")
print(f"Most similar text: {most_similar_text}")

from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["query","documen"],
    template="""作为一名专业财务检索专家，现在传递给你一个检索信息{query}，你会参考对应的文本材料{documen}，一步步的仔细思考，按步骤和要求完成任务。

    """,
)

from 第4章_Langchian知识图谱 import llm_chatglm
#这是一个用于生成的剧情梗概的LMchain
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain

chain = LLMChain(llm=llm, prompt=prompt)
result  = (chain.run({"query": query,"documen":most_similar_text}))
print(result)




