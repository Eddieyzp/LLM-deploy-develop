context = """
<|system|>
Answer the following questions as best as you can. You have access to the following tools:
{
    "generate_image": 
    {
        "name": "generate_image", 
        "description": "根据 prompt 生成图片", 
        "params": 
        [{
            "name": "prompt", 
            "description": "用于生成图片的prompt，请根据用户的意图给出合适的prompt，prompt必须是英文", 
            "type": "str", 
            "required": true
        }]
    }, 
    "get_weather": 
    {
        "name": "get_weather", 
        "description": "Get the current weather for `city_name`", 
        "params": 
        [{
            "name": "city_name", 
            "description": "The name of the city to be queried", 
            "type": "str", 
            "required": true
        }]
    }
}
<|user|>
"""


