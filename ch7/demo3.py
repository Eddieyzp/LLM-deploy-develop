import inspect
def get_source_code(function_name):
    # Get the source code of the function
    return inspect.getsource(function_name)

def add_fun(a,b):
    return  a + b

function_name = add_fun
source_code = get_source_code(function_name)

prompt = f"Given the function name and source code, generate an English language explanation of the function. Function Name: {function_name} Source Code:{source_code} Explanation,用中文回复。:         "
print(prompt)

from 第4章_Langchian知识图谱 import llm_chatglm
llm = llm_chatglm.ChatGLM()

response = llm(prompt)
print(response)