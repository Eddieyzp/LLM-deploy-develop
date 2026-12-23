# 导入PyTorch的神经网络库
import torch.nn

# 从peft库中导入LoraConfig类和get_peft_model函数
from peft import LoraConfig, get_peft_model

# 从modelscope库中导入AutoTokenizer，AutoModel，snapshot_download
from modelscope import AutoTokenizer, AutoModel, snapshot_download

# 定义模型的路径
model_path = "../chatglm3-6b"

# 从预训练路径中加载模型，并设置为半精度（减少显存使用）且移动到GPU上
model = AutoModel.from_pretrained(model_path, trust_remote_code=True).half().cuda()


# 定义一个函数用来打印模型中的可训练参数数量
def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    # 初始化可训练参数数量和所有参数数量
    trainable_params = 0
    all_param = 0

    # 遍历模型中的所有参数
    for _, param in model.named_parameters():
        # 计算所有参数的总数
        all_param += param.numel()
        # 如果参数需要梯度（即可训练的），则计算可训练参数的总数
        if param.requires_grad:
            trainable_params += param.numel()

            # 打印可训练参数的数量，所有参数的数量，以及可训练参数在所有参数中的百分比
    print(
        f"trainable params: {trainable_params} || "
        f"all params: {all_param} || "
        f"trainable: {100 * trainable_params / all_param}%"
    )


# 定义一个函数用来寻找模型中所有指定类型的层
def find_all_target_names(model, target_moude=torch.nn.Linear):
    # 创建一个集合来存储目标模块的名称
    lora_module_names = set()

    # 遍历模型中的所有模块
    for name, module in model.named_modules():
        # 如果模块的类型等于目标类型
        if type(module) == target_moude:
            # 将模块名称按照'.'进行分割
            names = name.split('.')
            # 如果名称只有一个部分，就添加第一个部分到集合中，否则添加最后一个部分
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

            # 如果集合中存在"lm_head"，则移除它，这是对于16位情况的特殊处理
    if "lm_head" in lora_module_names:  # needed for 16-bit
        lora_module_names.remove("lm_head")

        # 返回模块名称的列表
    return list(lora_module_names)


# 创建一个LoraConfig对象，设置相关参数
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["query_key_value"],  # 设置目标模块为"query_key_value"
    lora_dropout=0.05,  # 设置LoRA的dropout比率
    bias="none",  # 设置偏置类型为"none"
    task_type="CAUSAL_LM",  # 设置任务类型为"CAUSAL_LM"
)

# 使用get_peft_model函数获取微调后的模型
model = get_peft_model(model, lora_config)

# 打印微调后模型的可训练参数数量
print_trainable_parameters(model)

# 保存微调后的模型
model.save_pretrained("./lora_saver/lora_query_key_value.pth")
