result = ["问：中国工商银行股份有限公司2021年的净稳定资金比例是多少？答：根据提供的文本材料，2021年净稳定资金比例为128.18%。",
 "问：在2021年，中国工商银行股份有限公司有哪些其他资产？答：根据提供的文本材料，在2021年，中国工商银行股份有限公司的其他资产包括实物交易的大宗商品、提供的衍生产品初始保证金、净稳定资金比例衍生产品资产、相互依存的资产等。"]

target_file = "./alltxt/2022-03-31__中国工商银行股份有限公司__601398__工商银行__2021年__年度报告.txt"
split_id = 929
import json

# 写入JSON文件，格式化为JSON数组，每个对象之间换行
with open('data.json', 'w', encoding='utf-8') as f:
    # 首先写入一个方括号开始JSON数组
    f.write('[\n')
    for i, item in enumerate(result):
        # 使用json.dumps()来将字典转换为JSON字符串，并添加逗号和换行符
        f.write(json.dumps(item, ensure_ascii=False, indent=4))
        # 如果不是最后一个元素，添加逗号和换行符
        if i < len(result) - 1:
            f.write(',\n')
    # 写入结束方括号
    f.write('\n]')

print("数据已写入data.json文件，格式化为JSON数组，每个对象之间有换行分隔。")



