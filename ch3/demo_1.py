import gradio as gr

def process_image(img, filter_type):
    if filter_type == "Black and White":
        img = img.convert("L")
    return img

demo = gr.Interface(
    fn=process_image,
    inputs=[gr.Image(type="pil"), gr.Radio(["None", "Black and White"])],
    outputs="image"
)
demo.launch()