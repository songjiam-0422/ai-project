"""
图像分类 FastAPI 服务
"""
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
from PIL import Image
import io

# 导入预处理工具（等模型准备好后再实现）
# from utils.image_utils import preprocess_image

app = FastAPI(title="图像分类API", version="1.0")

# 配置跨域（允许前端访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量，存放模型
model = None
class_names = None  # 类别名称列表


@app.on_event("startup")
async def load_model():
    """服务启动时自动加载模型（只加载一次）"""
    global model, class_names
    
    # TODO: 等模型文件准备好后，取消注释以下代码
    # model_path = "models/your_model.pth"
    # model = torch.load(model_path, map_location="cpu")
    # model.eval()
    # class_names = ["类别1", "类别2", "类别3"]  # 替换成你的实际类别
    
    print("模型加载完成（当前为占位模式，请替换为真实模型）")


@app.get("/")
def read_root():
    return {"message": "图像分类API服务已启动", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    图像分类接口
    上传图片，返回分类结果
    """
    # 1. 读取上传的图片
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    # 2. 预处理
    # TODO: 等预处理函数准备好后取消注释
    # input_tensor = preprocess_image(image)
    
    # 3. 推理
    # TODO: 等模型准备好后取消注释
    # with torch.no_grad():
    #     output = model(input_tensor)
    #     _, predicted = torch.max(output, 1)
    #     confidence = torch.softmax(output, 1)[0][predicted].item()
    #     label = class_names[predicted.item()]
    
    # 临时占位返回
    return {
        "filename": file.filename,
        "message": "模型尚未加载，请先放置模型文件并实现预处理逻辑",
        "label": "placeholder",
        "confidence": 0.0
    }


@app.get("/model-info")
def model_info():
    """查看模型加载状态"""
    return {
        "model_loaded": model is not None,
        "num_classes": len(class_names) if class_names else 0,
        "class_names": class_names
    }
