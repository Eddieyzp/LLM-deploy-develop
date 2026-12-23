import json

from modelscope import AutoTokenizer, AutoModel, snapshot_download
#model_dir = snapshot_download("ZhipuAI/chatglm3-6b-32k", revision = "v1.0.0",cache_dir = "../chatglm3-6b-32k")
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()
model = model.eval()



