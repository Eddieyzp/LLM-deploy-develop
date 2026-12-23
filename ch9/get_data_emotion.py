from tqdm import tqdm
import torch

from dataset import tokenizer
tokenizer_emo = tokenizer.Tokenizer()

token_list = []
with open("./dataset/ChnSentiCorp.txt", mode="r", encoding="UTF-8") as emotion_file:
    for line in tqdm(emotion_file.readlines()):
        line = line.strip().split(",")

        text = "".join(line[1:]) + '※'
        token = tokenizer_emo.encode(text)
        for id in token:
            token_list.append(id)
token_list = torch.tensor(token_list*5)

class TextSamplerDataset(torch.utils.data.Dataset):
    def __init__(self, data = token_list, seq_len = 256):
        super().__init__()
        self.data = data
        self.seq_len = seq_len

    def __getitem__(self, index):
        rand_start = torch.randint(0, self.data.size(0) - self.seq_len, (1,))
        full_seq = self.data[rand_start : rand_start + self.seq_len + 1].long()
        return full_seq[:-1],full_seq[1:]


    def __len__(self):
        return self.data.size(0) // self.seq_len