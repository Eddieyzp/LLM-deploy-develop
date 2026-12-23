import gradio as gr
import os


def video_identity(video):
    #这里传递的是video的地址

    from modelscope.outputs import OutputKeys
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks

    colorizer = pipeline(Tasks.video_colorization, model='damo/cv_unet_video-colorization')
    result_file_path = colorizer(video)[OutputKeys.OUTPUT_VIDEO]    #这里返回的是result_file_oath

    return result_file_path


demo = gr.Interface(video_identity,
                    gr.Video(),
                    "playable_video",
                    examples=[os.path.join(os.path.dirname(__file__),"gray.mp4")],
                    cache_examples=True)

if __name__ == "__main__":
    demo.launch(share=True)