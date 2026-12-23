# 导入gradio库，并简写为gr
import gradio as gr


# 定义一个函数sentence_builder，该函数接受六个参数，并返回一个格式化的字符串
def sentence_builder(quantity, animal, countries, place, activity_list, morning):
    return f"""The {quantity} {animal}s from {" and ".join(countries)} went to the {place} where they {" and ".join(activity_list)} until the {"morning" if morning else "night"}"""


# 创建一个gradio应用界面，该界面会调用上面定义的sentence_builder函数
app = gr.Interface(
    # 指定要调用的函数
    fn=sentence_builder,

    # 指定函数的输入参数，每个输入参数都对应一个gradio的组件
    inputs=[
        # 一个滑动条，用户可以在2到20之间选择一个数字，初始值为4，标签为"Count"
        gr.Slider(2, 20, value=4, label="Count", info="Choose between 2 and 20"),

        # 一个下拉菜单，用户可以在"cat", "dog", "bird"中选择一个，标签为"Animal"
        gr.Dropdown(["cat", "dog", "bird"], label="Animal", info="Will add more animals later!"),

        # 一个复选框组，用户可以选择"USA", "Japan", "Pakistan"中的一个或多个，标签为"Countries"
        gr.CheckboxGroup(["USA", "Japan", "Pakistan"], label="Countries", info="Where are they from?"),

        # 一个单选按钮组，用户可以在"park", "zoo", "road"中选择一个，标签为"Location"
        gr.Radio(["park", "zoo", "road"], label="Location", info="Where did they go?"),

        # 一个下拉菜单，但允许用户选择多个选项，初始选项为"swam"和"slept"，标签为"Activity"
        gr.Dropdown(["ran", "swam", "ate", "slept"], value=["swam", "slept"], multiselect=True, label="Activity",
                    info="Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed auctor, nisl eget ultricies aliquam, nunc nisl aliquet nunc, eget aliquam nisl nunc vel nisl."
                    ),

        # 一个复选框，标签为"Morning"，用来表示活动是否在早上进行
        gr.Checkbox(label="Morning", info="Did they do it in the morning?"),
    ],

    # 指定函数的输出，这里使用一个文本框来显示生成的句子
    outputs=gr.Textbox()
)
# 启动应用
app.launch()
