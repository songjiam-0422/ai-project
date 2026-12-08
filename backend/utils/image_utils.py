"""
图像预处理工具
等你准备好模型后，把训练时的预处理代码复制到这里
"""
from PIL import Image

def preprocess_image(image: Image.Image):
    """
    图片预处理函数
    参数:
        image: PIL Image 对象
    返回:
        处理后的张量，可直接输入模型
    """
    # TODO: 根据你的模型训练时的预处理方式补充
    # 示例：
    # from torchvision import transforms
    # transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # ])
    # return transform(image).unsqueeze(0)
    pass
