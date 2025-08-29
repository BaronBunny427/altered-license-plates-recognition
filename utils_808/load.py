# 导入操作系统接口模块，用于文件路径操作
import os
# 导入PyTorch深度学习框架
import torch
# 导入CUDA后端优化模块
import torch.backends.cudnn as cudnn
from models.LPRNet import *
from utils.utils import *

# 从YOLOv5项目的models目录导入模型加载函数
from models.experimental import attempt_load
# 从utils.general导入通用工具函数：
# - check_img_size: 检查图像尺寸是否符合模型要求
# - non_max_suppression: 非极大值抑制，去除重复检测框
# - scale_coords: 将检测框坐标从缩放后的图像映射回原图
# - set_logging: 设置日志输出格式
from utils.general import check_img_size, non_max_suppression, scale_coords, set_logging
# 从utils.torch_utils导入PyTorch相关工具：
# - select_device: 自动选择最佳计算设备（CPU/GPU）
# - time_synchronized: 同步计时函数，确保GPU操作完成后再计时
from utils.torch_utils import select_device, time_synchronized

# 训练好的YOLOv5模型权重文件路径
MODEL_PATH = 'weights/8.25 new models/best_0825.pt'
# MODEL_PATH = 'weights/8.15 new models/best_0817.pt'
LPR_PATH = 'weights/lprnet_best.pth'

def load_model(device='', half=False):
    """
    加载YOLOv5模型函数
    参数:
        device: 计算设备，''表示自动选择，'cpu'表示CPU，'0'表示GPU0
        half: 是否使用半精度推理（FP16），可以加速推理但可能略微降低精度
    返回:
        model: 加载的YOLOv5模型
        device: 实际使用的设备
        half: 是否启用半精度
        stride: 模型的步长（用于图像尺寸检查）
        imgsz: 输入图像尺寸
        names: 类别名称列表
    """
    # 检查模型权重文件是否存在，如果不存在则抛出异常
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"权重文件不存在: {MODEL_PATH}")
    
    # 设置日志输出格式
    set_logging()
    # 自动选择最佳可用设备（优先GPU）
    device = select_device(device)
    # 半精度推理只在CUDA设备上支持，CPU不支持
    half &= device.type != 'cpu'
    
    # 使用attempt_load函数加载预训练模型，map_location指定加载到的设备
    model_det = attempt_load(MODEL_PATH, map_location=device)
    model_lpr = (LPR_PATH)
    # 获取模型的最大步长，通常是32
    stride = int(model_det.stride.max())
    # 设置输入图像尺寸为1080x1080像素
    imgsz = 1080
    # 检查图像尺寸是否能被步长整除，如果不能则自动调整
    imgsz = check_img_size(imgsz, s=stride)
    # 获取模型的类别名称，支持多GPU模型（model.module）和单GPU模型
    names = model_det.module.names if hasattr(model_det, 'module') else model_det.names
    
    # 如果启用半精度，将模型转换为FP16格式
    if half:
        model_det.half()
        
    model_lpr = LPRNet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0).to(device)
    model_lpr.load_state_dict(torch.load(LPR_PATH, map_location=torch.device('cpu')))
    print("load lpr pretrained model successful!")
    model_lpr.to(device).eval()
    
    # 在GPU上进行一次前向传播预热，提高后续推理速度
    # 创建一个全零的虚拟输入张量进行预热
    if device.type != 'cpu':
        model_det(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model_det.parameters())))
    
    # 打印模型加载成功信息
    print(f"模型加载成功: {MODEL_PATH}")
    print(f"设备: {device}, 类别: {names}")
    
    # 返回所有需要的模型相关信息
    return model_det, model_lpr, device, half, stride, imgsz, names