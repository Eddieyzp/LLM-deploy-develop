import torch
from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

#如果读者产生了爆显存，请使用int4量化处理
with torch.no_grad():
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).cpu().float()

model = model.eval()
response, history = model.chat(tokenizer, "你好", history=[])
print(response)
response, history = model.chat(tokenizer, "晚上睡不着应该怎么办", history=history)
print(response)
