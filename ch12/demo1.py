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



from collections import defaultdict
file_path = "../第13章/alltxt/2020-04-23__广西柳药集团股份有限公司__603368__柳药集团__2019年__年度报告.txt"
context_list = get_singel_jsonFile(file_path)
targer_dict = defaultdict(list)
target_field = ["基本每股收益","流动资产合计",'流动负债合计',"财务费用",'存货']
context_type = "excel"	#这里是对字段来源进行验证，要求从直接表格中获取而不是解释性的说明
for line in context_list:
    for field in target_field:
        try:
            if field in line:
                if str(line).startswith(context_type):
                    targer_dict[field].append(line)
        except:
            pass
for key in targer_dict:
    print(key)
    print(targer_dict[key])
    print("-----------------------------------------------")
