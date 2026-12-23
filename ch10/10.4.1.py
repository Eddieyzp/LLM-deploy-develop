import torch
from tqdm import tqdm
from peft import LoraConfig, get_peft_model
from modelscope import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset

# 定义模型目录路径
model_dir = "../../chatglm3-6b"

# 在不计算梯度的情况下加载预训练模型和分词器
with torch.no_grad():
    # 加载预训练的分词器
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # 加载预训练的模型，并将其转为半精度计算并移动到GPU上
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda()

# 定义LoRA配置
lora_config = LoraConfig(
    r=8,  # LoRA配置参数r
    lora_alpha=16,  # LoRA配置参数alpha
    target_modules=["query_key_value"],  # 需要应用LoRA的模块名称
    lora_dropout=0.05,  # LoRA配置中的dropout率
    bias="none",  # LoRA配置中的bias类型
    task_type="CAUSAL_LM",  # 任务类型，这里为因果语言模型
)

# 定义批处理大小和学习率
BATCH_SIZE = 1
LEARNING_RATE = 2e-4

# 定义设备类型，这里为CUDA（GPU）
device = "cuda"

# 根据LoRA配置获取PEFT模型
model = get_peft_model(model, lora_config)

# 打印模型中可训练的参数数量和占比
model.print_trainable_parameters()

# 导入get_data模块，该模块包含数据集和数据处理相关的函数或类
import get_data

# 创建训练数据集对象，该对象继承自Dataset类，负责提供训练数据
train_dataset = get_data.ChatDataset()

# 创建数据整合对象，用于在DataLoader中将多个数据样本整合成一个批次的数据
datacollect = get_data.DataCollatorForChatDataset()

# 创建数据加载器对象，用于在训练过程中批量加载数据，并进行打乱和整合
train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=datacollect))

# 定义损失函数，这里使用交叉熵损失函数，并设置忽略标签为-100
loss_fun = torch.nn.CrossEntropyLoss(ignore_index=-100)

# 定义优化器，这里使用AdamW优化器，并传入模型的所有参数和学习率
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# 定义学习率调度器，这里使用余弦退火学习率调度器，设置最大迭代次数、最小学习率和初始迭代次数
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2400, eta_min=2e-6, last_epoch=-1)

# 导入Accelerator类，该类用于管理和加速模型的训练和推断过程
from accelerate import Accelerator

# 创建Accelerator实例
accelerator = Accelerator()

# 使用accelerator.prepare方法准备训练相关的对象，包括数据加载器、模型和优化器，这一步会自动处理设备分配和数据并行等问题
train_loader, model, optimizer = accelerator.prepare(train_loader, model, optimizer)

# 开始进行两个epoch的训练
for epoch in range(2):
    # 使用tqdm模块创建进度条对象，total参数设置进度条的总长度，这里为训练集的总批次数
    pbar = tqdm(train_loader, total=len(train_loader))
    # 遍历数据加载器中的每一个数据字典（批次）
    for data_dict in pbar:
        # 在反向传播前先将所有参数的梯度缓存清零，防止梯度累加
        optimizer.zero_grad()
        # 获取输入数据的ID，并转移到设备上，然后去掉最后一个ID（通常为结束符）用于生成模型的输出预测
        input_ids = data_dict["input_ids"].to(device);
        input_ids = input_ids[:, :-1]
        # 获取标签数据，并转移到设备上，然后去掉第一个标签（通常为起始符）用于与模型的输出预测对齐
        labels = data_dict["labels"].to(device);
        labels = labels[:, 1:]
    # 将输入数据ID输入模型，得到模型的预测输出（logits）和其他输出（这里只用到了logits）
logits = model(input_ids)["logits"]
# 将logits变为一维，方便计算损失函数，大小为（总数据量，输出词汇表大小）
logits = logits.view(-1, logits.size(-1));

# 将labels也变为一维，大小和logits一致
labels = labels.view(-1)

# 计算损失函数值
loss = loss_fun(logits, labels)

# 使用加速器进行反向传播，计算梯度
accelerator.backward(loss)

# 使用优化器进行参数更新
optimizer.step()

# 执行学习率调度器，更新学习率
lr_scheduler.step()

# 设置进度条描述，显示当前epoch数，训练损失，和学习率
pbar.set_description(
    f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0] * 1000:.5f}")
# 保存模型
model.save_pretrained("./lora_saver/lora_query_key_value.pth")
