import torch
from modelscope import AutoTokenizer, AutoModel, snapshot_download

#model_dir = snapshot_download("./chatglm3-6b", revision = "v1.0.0") #注销联网验证代码
model_dir = "../chatglm3-6b"  #直接提供chatGLM3的存储地址

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
with torch.no_grad():
    # 采用GPU half方案的ChatGLM3
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()

model=model.eval()
content="""ChatGLM3-6B 是一个最强开源的、支持中英双语的大语言模型，
基于 General Language Model (GLM) 架构，具有 62 亿参数。
手机号 18888888888
结合模型量化技术，用户可以在消费级的显卡上进行本地部署（INT4 量化级别下最低只需 6GB 显存）。 
ChatGLM-6B 使用了较 ChatGPT 更为高级的技术，针对中文问答和对话进行了优化。
邮箱 123456789@qq.com
经过约 1T 标识符的中英双语训练，辅以监督微调、前馈自助、人类前馈强化学习等技术的加持，
账号:root 密码:xiaohua123
62 亿参数的 ChatGLM-6B 已经能生成相当符合人类偏好的回答，更多信息请参考我们的博客。
"""
Prompt='从上文中，提取"信息"(keyword,content)，包括:"手机号"、"邮箱"、"账号"、"密码"类型的实体，只输出这些实体，不要其他的。输出json格式内容'
input ='{}\n\n{}'.format(content,Prompt)
print(input)
response, history = model.chat(tokenizer, input, history=[])
print(response)
