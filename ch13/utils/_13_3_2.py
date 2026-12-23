[
    {
        "name": " get_stock_data",
        "description": "本地数据库中查询stock_data的工具函数",
        "parameters": {
            "type": "object",
            "properties":
                {

                "company_short_name": {
                    "type": "string",
                    "description": "这里是股票简称，股票名称，company_short_name",
                },
                "unit": {"type": "string"},

                "report_year": {
                    "type": "string",
                    "description": "这里是报告年份，report_year",

                },
                "unit": {"type": "string"},
            },
            "required": ["company_short_name","report_year"],
        },
    }
]

