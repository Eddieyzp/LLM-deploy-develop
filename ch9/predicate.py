import os
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import glm_model
from dataset import tokenizer
tokenizer_emo = tokenizer.Tokenizer()

import all_config
device = all_config.device

model = glm_model.GLMSimple(num_tokens=3700,dim=512)
model.to(device)
save_path = "./saver/glm_text_generator.pth"
model.load_state_dict(torch.load(save_path))

for _ in range(10):
    text = "酒店"
    prompt_token = tokenizer_emo.encode(text)
    prompt_token = torch.tensor(prompt_token).to(device)
    result_token = model.generate(seq_len=128, prompt=prompt_token)
    _text = tokenizer_emo.decode(result_token).split("※")[0]
    print(text + _text)
