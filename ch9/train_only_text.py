import os

from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

import glm_model
# constants
LEARNING_RATE = 2e-4
seq_length = 1024
BATCH_SIZE = 12

# helpers

import all_config
device = all_config.device

model = glm_model.GLMSimple(num_tokens=3700,dim=512)
model.to(device)

import get_data_emotion

train_dataset = get_data_emotion.TextSamplerDataset(seq_len=seq_length)
train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True))

save_path = "./saver/glm_text_generator.pth"
#model.load_state_dict(torch.load(save_path))

optimizer = torch.optim.AdamW(model.parameters(), lr = LEARNING_RATE)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max = 2400,eta_min=2e-6,last_epoch=-1)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(24):
    pbar = tqdm(train_loader,total=len(train_loader))
    for token_inp,token_tgt in pbar:
        token_inp = token_inp.to(device)
        token_tgt = token_tgt.to(device)
        logits,_ = model(token_inp)
        loss = criterion(logits.view(-1, logits.size(-1)), token_tgt.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()  # 执行优化器
        pbar.set_description(f"epoch:{epoch +1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0]*1000:.5f}")
    if (epoch + 1) % 2 == 0:
        torch.save(model.state_dict(), save_path)


