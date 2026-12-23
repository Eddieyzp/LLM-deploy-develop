import re,urllib.parse,urllib.request,urllib.error
from bs4 import BeautifulSoup as BS

# 搜索框中的搜索内容
query = '热播电视《繁花》中阿宝的扮演者是谁？'

# 获取bing搜索的结果
def get_bing_results(word):
    baseUrl = 'http://cn.bing.com/search?'  # Bing搜索的基础URL
    data = {'q': word}  # 构造查询参数，其中'q'表示查询关键字，word为用户输入的搜索词
    data = urllib.parse.urlencode(data)  # 将查询参数编码为URL格式
    url = baseUrl + data  # 拼接成完整的搜索URL
    print(url)  # 打印URL，用于调试

    try:
        html = urllib.request.urlopen(url)  # 尝试打开URL并获取响应内容
        soup = BS(html, "html.parser")  # 使用BeautifulSoup解析HTML内容，注意这里BS应该改为BeautifulSoup
        context = soup.findAll(class_="b_lineclamp4 b_algoSlug")  # 查找符合特定class属性的HTML元素，这里可能是搜索结果的容器
        results = ""  # 初始化一个空字符串用于存储处理后的搜索结果
        for i in range(len(context)):  # 遍历查找到的HTML元素
            if '\u2002·\u2002' not in str(context[i]):  # 如果元素中不包含特定字符（中间点·），则跳过
                continue
            results += (str(i) + '）')  # 将当前元素的索引添加到结果字符串中，并加上中文右括号
            # 分割字符串并移除HTML的</p>标签，这里假设搜索结果的标题和链接之间以中间点·分隔
            results += (str(context[i]).split('\u2002·\u2002')[1].replace('</p>', ''))
        return results, soup, context  # 返回处理后的搜索结果、soup对象以及原始的HTML元素，用于调试
    except urllib.error.HTTPError as e:  # 捕获HTTP错误
        print(e.code)  # 打印HTTP错误代码
        return None, None, None  # 在异常发生时返回None
    except urllib.error.URLError as e:  # 捕获URL错误
        print(e.reason)  # 打印URL错误原因
        return None, None, None  # 在异常发生时返回None

results, soup, context = get_bing_results(query)

pattern = re.compile(r'<[^>]+>')
context = [pattern.sub('', str(cont))  for cont in context]

from langchain.prompts import PromptTemplate

template = """
你是一个网页搜索助手，现在有一个问题{query}你需要回答，而同时会提供你一份参考文献{context},你要根据这个参考文献，仔细思考后回答。
如果找不到对应的答案，请回答“没有找到对应内容，请重试。”
"""
prompt = PromptTemplate(
    input_variables=["query","context"],
    template=template,
)

from 第4章 import llm_chatglm
llm = llm_chatglm.ChatGLM()

from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)
print(chain.run({"query":query,"context":context}))








