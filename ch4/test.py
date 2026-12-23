from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.prompts import PromptTemplate
from langchain.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.chains import LLMChain


class LangChainAndLocalModel:
    def __init__(self):
        print("Trying to load LangChainAndLocalModel...")

    # 尝试把本地部署的模型和langchain结合起来
    def integrate_model_langchain(self):
        #template_hu = "作为一名专业的导游，简单地说下{location}有什么值得去的地方，特别是在{view}"
        # 定义模板
        prompt = PromptTemplate(
            input_variables=["location", "view"],  # 修改为列表形式
            template="作为一名专业的导游，简单地说下{location}有什么值得去的地方，特别是在{view}"
        )

        print("开始加载模型...")
        model_path = "../chatglm3-6b/"
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cpu", local_files_only=True,trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,trust_remote_code=True)
        print("模型加载完成...")
        location = "杭州"
        view = "西湖"
        # 定义prompt
        # 创建一个pipeline
        hf = pipeline('text-generation', model=model, tokenizer=tokenizer,max_length=512)
        llm = HuggingFacePipeline(pipeline=hf, model_kwargs={"max_new_tokens": 150})  # 创建一个langchain的llm对象
        print("Human: ",prompt.template.format(location=location, view=view))
        print("开始推理...")
        # 定义链
        chain = LLMChain(llm=llm, prompt=prompt)
        #chain = prompt | llm
        #response = chain.invoke({"location":"济南", "view":"千佛山"})
        response = chain.invoke({"location": "杭州", "view": "西湖"})
        #response = chain.run(location=location, view=view)
        print("AI: ", response)
        print("Done...")

if __name__ == "__main__":
    LangChainAndLocalModel().integrate_model_langchain()