# 导入PyTorch库，一个用于深度学习的开源库
import torch

# 导入tqdm模块，用于显示进度条
from tqdm import tqdm

# 从peft模块导入LoraConfig类和get_peft_model函数，用于Lora方式的模型微调
from peft import LoraConfig, get_peft_model

# 从modelscope模块导入AutoTokenizer和AutoModel，用于加载预训练模型和相关的tokenizer
from modelscope import AutoTokenizer, AutoModel

# 从torch.utils.data导入DataLoader和Dataset，用于构建数据加载器
from torch.utils.data import DataLoader, Dataset

# 定义模型目录路径
model_dir = "../chatglm3-6b"

# 在不需要计算梯度的环境下（即不进行反向传播）
with torch.no_grad():
    # 从预训练模型目录加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # 从预训练模型目录加载模型并转为半精度计算，同时移动到GPU上
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()

# 定义一个Lora配置对象，配置Lora相关的参数
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["query_key_value"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",  # SEQ_2_SEQ_LM
)

# 定义批次大小和学习率
BATCH_SIZE = 1
LEARNING_RATE = 2e-4

# 定义设备为cuda，表示将使用GPU进行计算
device = "cuda"

# 使用get_peft_model函数对模型进行Lora微调
model = get_peft_model(model, lora_config)

# 打印模型中可训练的参数
model.print_trainable_parameters()

# 导入get_data模块，这个模块应该包含了数据集相关的定义
import get_data

# 创建一个训练数据集对象
train_dataset = get_data.ChatDataset()

# 创建一个数据整合对象，用于在DataLoader中对数据进行处理
datacollect = get_data.DataCollatorForChatDataset()

# 创建一个数据加载器对象，设定批次大小、是否打乱数据、以及数据的整合方式等
train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=datacollect))

# 定义损失函数为交叉熵损失函数，忽略标签为-100的部分
loss_fun = torch.nn.CrossEntropyLoss(ignore_index=-100)

# 使用AdamW优化器，对模型参数进行优化，设定学习率等参数
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# 定义学习率调度器，使用余弦退火方式调整学习率，设定最大迭代次数、最小学习率等参数
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2400, eta_min=2e-6, last_epoch=-1)

# 开始进行2个epoch的训练
for epoch in range(2):
    # 使用tqdm创建进度条
    pbar = tqdm(train_loader, total=len(train_loader))

    for data_dict in pbar:  # 遍历训练集，data_dict为每个样本的数据字典
        optimizer.zero_grad()  # 将模型参数的梯度归零
        # 将输入数据转移到设备上，并去掉最后一个token
        input_ids = data_dict["input_ids"].to(device);
        input_ids = input_ids[:, :-1]
        # 将标签数据转移到设备上，并去掉第一个token
        labels = data_dict["labels"].to(device);
        labels = labels[:, 1:]

        # 将输入数据传入模型，得到模型的预测结果logits
        logits = model(input_ids)["logits"]
        # 改变logits和labels的形状，以便于计算损失
        logits = logits.view(-1, logits.size(-1));
        labels = labels.view(-1)
        # 计算预测结果logits和实际标签labels的损失值
        loss = loss_fun(logits, labels)

        loss.backward()  # 对损失值进行反向传播，计算模型参数的梯度
        optimizer.step()  # 使用优化器更新模型的参数
        lr_scheduler.step()  # 更新学习率
        # 设置进度条的描述，显示当前轮数、训练损失和学习率
        pbar.set_description(
            f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0] * 1000:.5f}")

    # 保存训练好的模型参数
model.save_pretrained("./lora_saver/lora_query_key_value.pth")
