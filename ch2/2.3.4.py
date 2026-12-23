import torch
from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = snapshot_download("ZhipuAI/chatglm3-6b", revision = "v1.0.0")
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

with torch.no_grad():
    #采用GPU half方案的ChatGLM3
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()

model = model.eval()
response, history = model.chat(tokenizer, "你好", history=[])
print(response)
#response, history = model.chat(tokenizer, "晚上睡不着应该怎么办", history=history)
response, history = model.chat(tokenizer, "太极拳是谁创造的？", history=history)
print(response)
