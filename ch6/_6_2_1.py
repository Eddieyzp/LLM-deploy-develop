target_file = "./alltxt/2022-03-31__中国工商银行股份有限公司__601398__工商银行__2021年__年度报告.txt"
print(target_file)

def get_singel_jsonFile(file_path):
    import json

    context_list = []
    # 假设txt文件的内容是这样的，每一行都是一个json对象
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

        for line in lines:
            # 将每一行的字符串转换为字典
            data = json.loads(line)

            # 提取并打印'inside'字段的值
            _line = (data.get('type') + "_" + data.get('inside'))
            context_list.append(_line)
    return context_list

context_list = get_singel_jsonFile(target_file)
context = "".join(context_list)
print(context)

"-----------------------------------------------------------------------------"