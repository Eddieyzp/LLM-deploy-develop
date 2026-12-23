import time
import gradio as gr
import os
import random

def add_text(history,text):
    history = history + [(text, None)]
    return history,""

def add_file(history, file):
    history = history + [((file.name,), None)]
    return history,""

def bot(history):
    response = "**That's cool!**"
    history[-1][1] = ""
    for character in response:
        history[-1][1] += character
        time.sleep(0.05)
        yield history

def print_like_dislike(x: gr.LikeData):
    print(x.index, x.value, x.liked)

#chatbot.like(print_like_dislike, None, None)

app = gr.Blocks()
with app:
    chatbot = gr.Chatbot([],    #初始值为空
            elem_id = "chatbot",   #给回复bot起一个名字
            bubble_full_width=False,#这个参数决定了聊天泡泡（即消息框）是否应该占据全宽。设置为 False 意味着聊天泡泡不会占据全宽。
            avatar_images=(None, (os.path.join(os.path.dirname(__file__), "apic.jpg"))),#这个参数用来设置聊天机器人和用户的头像。
        )

    with gr.Row():
        txt = gr.Textbox(
            show_label=False,   #这个参数决定了是否显示文本框的标签。标签通常用于指示文本框的用途或期望的输入类型。
            placeholder="Enter text and press enter, or upload an image",   #这个参数设置了文本框的占位符文本。占位符文本是在文本框为空时显示的浅色文本，用于提示用户应该输入什么内容
            container=False,    #这个参数决定了文本框是否应该被包含在一个容器中。容器通常用于提供额外的样式或布局控制。由于这里设置为 False，文本框将不会被包含在任何容器中，它将作为一个独立的元素呈现。
            autofocus=True
        )

        btn = gr.UploadButton("上传文件📁", file_types=["image", "video", "audio"])

    txt_msg = txt.submit(add_text,[chatbot,txt],[chatbot,txt],queue=False).then(bot, chatbot, chatbot,api_name = "bot_response")
    file_msg = btn.upload(add_file,[chatbot, btn], [chatbot,txt], queue=False).then(bot, chatbot, chatbot ,api_name = "file_upload"  )
    chatbot.like(print_like_dislike, None, None)

app.launch()

