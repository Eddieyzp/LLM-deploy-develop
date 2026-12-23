import torch
import torch.nn as nn
from bitsandbytes.nn import Linear8bitLt

from modelscope import AutoTokenizer, AutoModel, BitsAndBytesConfig
model_dir = "../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
with torch.no_grad():

    #面是采用量化方案的ChatGLM3，对应于显存不够的读者使用
    #model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float16,
    #                                              load_in_4bit=True, quantization_config=BitsAndBytesConfig(
    #         load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    #         bnb_4bit_quant_type="nf4"))

    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float16,
                                                 load_in_8bit=True,
                                       quantization_config=BitsAndBytesConfig(
          load_in_8bit=True, bnb_8bit_compute_dtype=torch.float16, bnb_8bit_use_double_quant=True,
    bnb_8bit_quant_type="nf4"))

model = model.eval()
response, history = model.chat(tokenizer, "你好", history=[])
print(response)
response, history = model.chat(tokenizer, "晚上睡不着应该怎么办", history=history)
print(response)
