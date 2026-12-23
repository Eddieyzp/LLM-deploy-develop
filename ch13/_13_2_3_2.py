from utils import util_tools,get_model
from _13_2_2 import get_financial_report

model,tokenizer = get_model.model,get_model.tokenizer
system_info = {"role": "system","content": "你是一名专业的价值投资者，你的任务是认真阅读给你的财报，并根据要求对其中的数据进行抽取，要严格比对给你的字段，不要凭空猜测。"}
_, history = model.chat(tokenizer, "", history=[system_info])

import csv
csvfile = open('financial_reports.csv', 'a', newline='', encoding='utf-8-sig')
writer = csv.DictWriter(csvfile, fieldnames=["基本每股收益","流动资产合计","流动负债合计","财务费用","存货","company_name","company_id","company_short_name","report_year"])
writer.writeheader()
financial_report_files_path = util_tools.find_txt_files(directory="./alltxt")
for financial_report_file_path in financial_report_files_path:
    if "柳药集团" in financial_report_file_path:
        financial_reports = (financial_report_file_path.split("__"))
        company_name = financial_reports[1];
        company_id = financial_reports[2];
        company_short_name = financial_reports[3];
        report_year = financial_reports[4]
        try:
            result_dict = get_financial_report(file_path=financial_report_file_path,history=history, model=model,tokenizer=tokenizer)
        except:
            result_dict = {'基本每股收益': -100, '流动资产合计': -10, '流动负债合计': -100, '财务费用': -100,    '存货': -100}

        result_dict["company_name"] = company_name;    result_dict["company_id"] = company_id;
        result_dict["company_short_name"] = company_short_name;    result_dict["report_year"] = report_year;
        writer.writerow(result_dict)
csvfile.close()



