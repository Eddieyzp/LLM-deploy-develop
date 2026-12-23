import torch
import tool_register
from modelscope import AutoTokenizer, AutoModel, snapshot_download
with torch.no_grad():
    model_dir = "../../chatglm3-6b"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(8).cuda()
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()


tools = tool_register.get_tools()

#拼装系统信息
system_info = {"role": "system", "content": "你现在是一个现代美妆助手，首先需要根据查询的天气情况，你可以使用工具箱tools中的工具。然后用中文根据查询出的天气结果给出美妆建议。", "tools": tools}

location = "上海"
season = "春天"
gender = "女性"
age = "21"
background_location = f"我是{gender}，年龄是{age}，所在地是{location}，现在的季节是{season}。"

background_knowledge = "参考资料："
with open("./美妆知识.txt","r",encoding="UTF-8") as f:
    lines = f.readlines()
    for line in lines:
        line = line.strip()
        background_knowledge += (line)

