import time
import gradio as gr
import os
import random

def response(message,chat_history):
    bot_response = random.choice(["How are you?", "I love you", "I'm very hungry"])
    chat_history.append((message, bot_response))
    time.sleep(2)
    return "",chat_history	#response返回的第一个空值，是为了将输入msg内容置零

app = gr.Blocks()
with app:
    chatbot = gr.Chatbot()
    msg = gr.Textbox(autofocus=True)
    clear = gr.ClearButton([msg, chatbot])
    msg.submit(response,[msg,chatbot],[msg,chatbot])	#sumbit是采用键盘的回车

app.launch()
