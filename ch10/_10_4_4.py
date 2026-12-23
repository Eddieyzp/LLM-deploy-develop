import torch
import torch.nn as nn
from bitsandbytes.nn import Linear8bitLt

fp16_model = nn.Sequential(
    nn.Linear(32, 32),
    nn.Linear(32, 32)
).half().to("cuda")

int8_model = nn.Sequential(
    Linear8bitLt(32, 32, has_fp16_weights=False),
    Linear8bitLt(32, 32, has_fp16_weights=False)
).to("cuda")

print("FP16:",fp16_model[0].weight[0,:5])
print("INT8:",int8_model[0].weight[0,:5])

from modelscope import AutoTokenizer, AutoModel, BitsAndBytesConfig
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
with torch.no_grad():
    #面是采用量化方案的ChatGLM3，对应于显存不够的读者使用
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(8).cuda()



model = model.eval()
response, history = model.chat(tokenizer, "你好", history=[])
print(response)
response, history = model.chat(tokenizer, "晚上睡不着应该怎么办", history=history)
print(response)
