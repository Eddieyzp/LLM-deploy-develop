import uvicorn
from fastapi import FastAPI,Body
from fastapi.responses import JSONResponse
from typing import Dict

app = FastAPI()

from modelscope import AutoTokenizer, AutoModel, snapshot_download
model_dir = "../chatglm3-6b-32k"           #直接提供chatGLM3的存储地址
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
#model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).half().cuda() #.cuda()  #
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).quantize(4).cuda()

@app.post("/chat")
def f1(data: Dict):
    query = data["query"]
    history = data["history"]
    if history == "":
        history = []

    response, history = model.chat(tokenizer, query, history=history, top_p=0.95, temperature=0.95)

    response = {"response": response,"history":history}
    return JSONResponse(content=response)

if __name__ == "__main__":
    uvicorn.run(app, host='127.0.0.1', port=7866)
