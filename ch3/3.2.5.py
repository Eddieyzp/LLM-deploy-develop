import torch,torchvision
# 加载与训练中使用的相同结构的模型
def load_model(checkpoint_path, num_classes = 2,device = "cuda"):
    # 加载预训练的ResNet50模型
    model = torchvision.models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()  #将模型设置在验证模式
    return model

from torchvision import transforms
def preprocess_image(image):
        image_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = image_transform(image).unsqueeze(0)
        return image

model = load_model("./checkpoint/latest_checkpoint.pth")
def predict(image):
    classes = {'0': 'cat', '1': 'dog'}  # Update or extend this dictionary based on your actual classes
    image = preprocess_image(image)  # Using the image size from training
    with torch.no_grad():
        outputs = model(image)
        # Apply softmax to get probabilities
        probabilities = torch.nn.functional.softmax(outputs, dim=1).squeeze()
    # Mapping class labels to probabilities
    class_probabilities = {classes[str(i)]: float(prob) for i, prob in enumerate(probabilities)}
    return class_probabilities

import gradio as gr
# 定义gradio Interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),	#参数解释在下图后方
    outputs=gr.Label(num_top_classes=2),
    title="Cat vs Dog Classifier",
)

if __name__ == "__main__":
    iface.launch()
