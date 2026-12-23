from typing import List
from rank_bm25 import BM25Okapi

def get_top_n_sim_text(query: str, documents: List[str], top_n: int = 3) -> List[str]:
    tokenized_corpus = [list(doc) for doc in documents]  # 将文档拆分为字符列表
    bm25 = BM25Okapi(tokenized_corpus)  # 初始化BM25模型

    tokenized_query = list(query)  # 将查询语句拆分为字符列表
    results = bm25.get_top_n(tokenized_query, tokenized_corpus, n=top_n)  # 获取最相关的n个文档

    results = ["".join(res) for res in results]  # 将字符列表转换回字符串
    return results

# 示例用法
prompt_text = "红色好看还是绿色好看"
context_list = ["今天晚上吃什么", "你家电话多少","哪个颜色好看",  "明天的天气是晴天", "晚上的月亮好美呀"]

sim_results = get_top_n_sim_text(query=prompt_text, documents=context_list, top_n=1)
print(sim_results)


















































