import torch
def preprocess(conversations, tokenizer, max_tokens=None):
    """
    Preprocess the data by tokenizing.
    """
    all_input_ids = []  # 存储所有处理后的输入ID
    all_labels = []  # 存储所有的标签

    for conv in conversations:  # 对于每一组对话
        roles = [msg["role"] for msg in conv]  # 获取对话中每个人的角色，例如“SYSTEM”, “ASSISTANT”或“USER”
        messages = [msg["content"] for msg in conv]  # 获取对话中每个人的消息内容
        # 断言第一个角色不是“ASSISTANT”和最后一个角色是“ASSISTANT”
        #  这个可以使用也可以不使用
        assert roles[0] != "ASSISTANT"
        assert roles[-1] == "ASSISTANT"
        input_messages = []  # 存储需要输入的消息

        # 根据角色将消息添加到input_messages中，"ASSISTANT"和"USER"的消息都被添加
        for role, msg in zip(roles, messages):
            if role == "ASSISTANT":
                input_messages.append(msg)
            elif role == "USER":
                input_messages.append(msg)
        #使用ChatGLM3的tokeninzer进行token处理
        tokenized_input = tokenizer(input_messages, add_special_tokens=False)  # 对输入消息进行token化
        input_ids = []  # 初始化本次对话的输入ID
        labels = []  # 初始化本次对话的标签

        # 根据第一个角色是"SYSTEM"还是其他角色来添加初始的输入ID和标签
        if roles[0] == "SYSTEM":
            #起始位置拼接特定的token ID
            input_ids.extend([64790, 64792, 64794, 30910, 13])
            input_ids.extend(tokenized_input.input_ids[0])
            labels.extend([-100] * (len(tokenized_input.input_ids[0]) + 5))     #将label设置成-100，这是由于在交叉熵计算时，-100对应的位置不参与损失值计算
        else:
            #起始位置拼接特定的token ID
            input_ids.extend([64790, 64792])
            labels.extend([-100] * 2)    #将label设置成-100，这是由于在交叉熵计算时，-100对应的位置不参与损失值计算

            # 根据每个人的角色和token化的消息，添加输入ID和标签
        for role, msg in zip(roles, tokenized_input.input_ids):
            if role == "USER":
                if roles[0] == "SYSTEM":
                    labels.extend([-100] * (len(msg) + 5))
                    input_ids.extend([13, 64795, 30910, 13])
                else:
                    #将label设置成-100，这里是USER提问部分，不参与损失函数计算
                    labels.extend([-100] * (len(msg) + 4))
                    #添加USER对话开始的起始符
                    input_ids.extend([64795, 30910, 13])
                input_ids.extend(msg)   #将当前的消息token添加到输入ID列表中
                input_ids.extend([64796])   #添加USER对话结束符
                print("USER", msg)  # 打印USER的消息和对应的token IDs


            elif role == "ASSISTANT":  # 当角色为"ASSISTANT"时
                msg += [tokenizer.eos_token_id]  # 在消息后面添加一个结束token的ID
                #这里的作用
                labels.extend([30910, 13])  #添加ASSISTANT对话开始的起始符
                labels.extend(msg)  # 将当前的消息token添加到标签列表中

                input_ids.extend([30910, 13])  #添加ASSISTANT对话开始的起始符
                input_ids.extend(msg)  # 将当前的消息token添加到输入ID列表中
                print("ASSISTANT", msg)  # 打印ASSISTANT的消息和对应的token IDs

        if max_tokens is None:  # 如果没有设定最大token数量
            # 则使用tokenizer的模型最大长度作为最大token数量
            max_tokens = tokenizer.model_max_length
        # 将输入ID列表转化为LongTensor，并截取前max_tokens个token
        input_ids = torch.LongTensor(input_ids)[:max_tokens]
        # 将标签列表转化为LongTensor，并截取前max_tokens个token
        labels = torch.LongTensor(labels)[:max_tokens]
        # 判断输入ID的tensor和标签的tensor形状是否相同，确保一一对应
        assert input_ids.shape == labels.shape
        all_input_ids.append(input_ids)  # 将处理后的输入ID添加到所有输入ID列表中
        all_labels.append(labels)  # 将处理后的标签添加到所有标签列表中

    return dict(input_ids=all_input_ids, labels=all_labels)

import json
import torch
from torch.utils.data import Dataset
from modelscope import AutoTokenizer
from dataset import utils

#载入第一步的数据集
with open("dataset/chatGLM3_dataFormatted_sample.json", "r", encoding="UTF-8") as j_file:
    j_dict = json.load(j_file)

#实例化ChatGLM3中的tokenizer函数
model_dir = "../../chatglm3-6b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 定义一个名为ChatDataset的类，该类继承自Dataset类，用于处理聊天数据集
class ChatDataset(Dataset):
    # 初始化函数，接收以下参数：
    # conversations: 一个包含对话数据的字典，默认为j_dict
    # tokenizer: 用于tokenization的工具，默认为tokenizer
    # max_tokens: 最大token数量限制，默认为None
    def __init__(self, conversations: {} = j_dict, tokenizer=tokenizer, max_tokens=None):
        # 通过super()调用父类Dataset的初始化函数
        super(ChatDataset, self).__init__()

        # 使用utils.preprocess函数预处理对话数据，得到处理后的数据字典
        data_dict = utils.preprocess(conversations, tokenizer, max_tokens)

        # 从处理后的数据字典中提取input_ids和labels，并保存到类的属性中
        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]

        # 重写__len__方法，返回处理后的input_ids的长度，即数据集的大小

    def __len__(self):
        return len(self.input_ids)

        # 重写__getitem__方法，使得可以通过索引i获取数据集中第i个样本的input_ids和labels

    def __getitem__(self, i):
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])

class DataCollatorForChatDataset(object):

    # 初始化函数，这里没有接收特定的参数。
    def __init__(self):
        # 初始化一个属性 padding_value，并设置其值为0。这个属性后续用于 padding 操作。
        self.padding_value = 0

        # 定义一个特殊方法 __call__，这使得类的实例能够像函数一样被调用。

    def __call__(self, instances):
        # instances 参数应该是一个包含多个实例的列表，每个实例都是一个字典，包含 'input_ids' 和 'labels'。
        # 通过列表推导式，分别提取每个实例的 'input_ids' 和 'labels'，并组成新的列表。
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))

        # 使用 torch.nn.utils.rnn.pad_sequence 函数对 input_ids 列表进行 padding 操作，使得所有的序列长度一致。
        # 参数 batch_first=True 表示输入的数据是 batch-major，即第一个维度是 batch 维度。
        # 参数 padding_value=self.padding_value 表示用 0 进行 padding。
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.padding_value)

        # 与上面类似，对 labels 列表进行 padding 操作，但是这里使用 -100 进行 padding。
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

        # 返回一个字典，包含经过处理后的 input_ids, labels, 以及根据 input_ids 生成的 attention_mask。
        # attention_mask 是一个布尔类型的张量，它的作用是在模型处理输入时，告诉模型哪些部分是真正的内容，哪些部分是 padding。
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.padding_value),
        )
