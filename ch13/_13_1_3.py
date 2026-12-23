from utils import util_tools



file_path = "./alltxt/2020-03-28__中国工商银行股份有限公司__601398__工商银行__2019年__年度报告.txt"



context_list = util_tools.get_singel_jsonFile(file_path)

query = "2019年财务"


