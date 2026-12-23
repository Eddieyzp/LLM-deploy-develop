import gradio as gr

# def greet(name):
#     return "Hello " + name + "!"
# demo = gr.Interface(fn=greet, inputs=gr.Textbox(), outputs=gr.Label())
# demo.launch()

import gradio as gr

def process_data(text, image):
    # 假设这里有数据处理逻辑
    processed_text = text.upper()
    return processed_text, image

demo = gr.Interface(
    fn=process_data,
    inputs=[gr.Textbox(label="输入文本"), gr.Image(label="上传图片")],
    outputs=[gr.Text(label="处理后的文本"), gr.Image(label="原始图片")]
)
demo.launch()

