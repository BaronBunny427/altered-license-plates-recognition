import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'  # 或者 'wayland'
# 导入计算机视觉库，用于图像和视频处理
import cv2
# 导入PyTorch深度学习框架
import torch
# 导入CUDA后端优化模块
import torch.backends.cudnn as cudnn
# 导入操作系统接口模块，用于文件路径操作
# import os
# 导入时间模块，用于时间戳和性能计时
import time
# 导入系统特定的参数和函数
import sys
# 导入路径操作库，提供面向对象的路径接口
from pathlib import Path
# 导入垃圾回收模块，用于主动清理内存
import gc
# 添加numpy导入
import numpy as np
from models.LPRNet import *
from utils.utils import *
# 导入Pillow库，用于在图像上绘制中文字符
from PIL import Image, ImageDraw, ImageFont
# 添加threading导入用于弹窗
import threading

# 获取当前脚本文件的绝对路径
FILE = Path(__file__).absolute()
# 将当前脚本所在目录添加到Python搜索路径中，以便导入项目内的模块
sys.path.append(FILE.parents[0].as_posix())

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
# 从utils.datasets导入图像预处理函数letterbox，用于图像缩放和填充
from utils.datasets import letterbox

# 训练好的YOLOv5模型权重文件路径
MODEL_PATH = 'weights/8.15 new models/best_0817.pt'
LPR_PATH = 'weights/lprnet_best.pth'
# 检测结果输出目录，所有保存的图片将存储在这里
OUTPUT_DIR = 'realtime_output'

def variance_of_laplacian(image):
    """
    计算图像的拉普拉斯方差，用于评估图像清晰度
    较高的值表示图像更清晰
    """
    # 转换为灰度图像
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image 
    # 计算拉普拉斯算子
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    
    # 计算方差
    return lap.var()

def clean_gpu_memory():
    """
    更彻底地清理GPU内存，防止CUDA OOM错误
    """
    # 触发Python的垃圾回收机制 - 首先清理Python对象
    gc.collect(0)
    gc.collect(1)
    gc.collect(2)
    
    # 释放所有未使用的缓存内存
    if torch.cuda.is_available():
        # 同步所有CUDA操作，确保所有CUDA操作完成
        torch.cuda.synchronize()
        # 清空CUDA缓存
        torch.cuda.empty_cache()
        
        # 获取显存使用情况
        allocated = torch.cuda.memory_allocated() / 1024 / 1024
        reserved = torch.cuda.memory_reserved() / 1024 / 1024
        max_memory = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        usage_percent = (reserved / max_memory) * 100
        
        print(f"GPU内存状态: 分配={allocated:.1f}MB, 保留={reserved:.1f}MB, 使用率={usage_percent:.1f}%")
        
        # 如果内存使用率过高，输出警告并执行额外的清理操作
        if usage_percent > 90:
            print(f"⚠️ 警告: 内存使用率高达 {usage_percent:.1f}%，可能导致内存溢出!")
            # 再次触发垃圾收集
            gc.collect(0)
            gc.collect(1)
            gc.collect(2)
            torch.cuda.empty_cache()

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
    # 设置输入图像尺寸为640x640像素
    imgsz = 640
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


class PopupWindow:
    """弹窗类，用于显示真/假结果"""
    def __init__(self):
        self.active_popup = None
        self.popup_lock = threading.Lock()
    
    def show_result(self, result_text, duration=5.0):
        """显示结果弹窗，持续指定时间"""
        with self.popup_lock:
            # 如果有活跃的弹窗，先关闭
            if self.active_popup is not None:
                try:
                    cv2.destroyWindow(self.active_popup)
                except:
                    pass
        
            # 创建新的弹窗窗口名
            window_name = f"检测结果_{int(time.time())}"
            self.active_popup = window_name
        
            # 创建一个大的画布用于显示结果
            popup_height = 400
            popup_width = 600
            popup_img = np.ones((popup_height, popup_width, 3), dtype=np.uint8) * 255  # 白色背景
        
            # 根据结果设置颜色
            if result_text == "真":
                color = (0, 255, 0)  # 绿色
                bg_color = (240, 255, 240)  # 浅绿背景
            else:
                color = (0, 0, 255)  # 红色
                bg_color = (255, 240, 240)  # 浅红背景
        
            # 设置背景色
            popup_img[:, :] = bg_color
        
            # 绘制边框
            cv2.rectangle(popup_img, (10, 10), (popup_width-10, popup_height-10), color, 5)
        
            # 使用Pillow绘制中文文字
            pil_img = Image.fromarray(cv2.cvtColor(popup_img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
        
            # 尝试加载字体
            try:
                font_path = 'fonts/simsun.ttc'
                if os.path.exists(font_path):
                    font = ImageFont.truetype(font_path, 120)  # 超大字体
                else:
                    font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()
        
            # 计算文字位置（居中）
            try:
                bbox = draw.textbbox((0, 0), result_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
            except:
                text_width, text_height = 120, 120  # 默认尺寸
        
            text_x = (popup_width - text_width) // 2
            text_y = (popup_height - text_height) // 2
        
            # 绘制文字（带阴影效果）
            # 阴影
            draw.text((text_x + 3, text_y + 3), result_text, font=font, fill=(128, 128, 128))
            # 主文字
            rgb_color = (color[2], color[1], color[0])  # BGR转RGB
            draw.text((text_x, text_y), result_text, font=font, fill=rgb_color)
        
            # 转换回OpenCV格式
            popup_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
            # 添加状态文字
            status_text = f"车牌判定结果: {result_text}牌 (显示{duration:.0f}秒)"
            cv2.putText(popup_img, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (0, 0, 0), 2)
        
            # 显示弹窗
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.moveWindow(window_name, 100, 100)  # 设置窗口位置
            cv2.resizeWindow(window_name, popup_width, popup_height)
            cv2.imshow(window_name, popup_img)
            cv2.waitKey(1)  # 强制刷新显示
        
            # 记录弹窗显示时间
            self.popup_start_time = time.time()
            self.popup_duration = duration


class RealtimeDetector:
    """
    实时检测器类
    负责实时读取视频流，进行目标检测，并保存检测结果
    """
    
    def __init__(self, video_url, conf_thres=0.8, lap_thres=500, iou_thres=0.45, device='', half=False):
        """
        初始化实时检测器
        参数:
            video_url: 视频源，可以是摄像头索引(0)、RTSP流、HTTP流或视频文件路径
            conf_thres: 置信度阈值，低于此值的检测结果将被过滤
            iou_thres: NMS的IoU阈值，用于去除重复检测框
            device: 计算设备
            half: 是否使用半精度推理
        """
        # 保存视频源地址
        self.video_url = video_url
        # 保存置信度阈值
        self.conf_thres = conf_thres
        # laplace thres
        self.lap_thres = lap_thres
        # 保存IoU阈值
        self.iou_thres = iou_thres
        
        # 创建输出目录，exist_ok=True表示目录已存在时不报错
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 加载YOLOv5模型，只在初始化时加载一次，提高效率
        print('正在加载YOLOv5模型...')
        self.model_det, self.model_lpr, self.device, self.half, self.stride, self.imgsz, self.names = load_model(device, half)
        print('模型加载完成')
        
        # 初始化统计计数器
        self.frame_count = 0        # 处理的总帧数
        self.detection_count = 0    # 检测到目标的帧数
        self.saved_count = 0        # 保存的图片数量
        
        # 新的跟踪逻辑所需的数据结构
        # 字典，键为车牌号，值为该车牌的数据
        self.tracked_plates = {}

        # 中文字符字体设置 - 增大字体大小到80
        font_path = 'fonts/simsun.ttc' # 使用项目中的字体文件
        if os.path.exists(font_path):
            self.font = ImageFont.truetype(font_path, 80) # 字体大小增加到80
        else:
            print(f"警告: 字体文件未找到 at '{font_path}'. 将无法绘制中文。")
            self.font = None

        # 内存监控相关变量
        self.last_memory_clean_time = time.time()  # 上次清理内存的时间
        
        # 初始化弹窗管理器
        self.popup_window = PopupWindow()
        
        # 显示窗口的尺寸设置
        self.display_width = 600   # 1080p宽度
        self.display_height = 600  # 1080p高度 + 标题区域
        self.title_height = 100     # 标题区域高度
        self.video_height = 500    # 视频显示区域高度
        
    def detect_frame(self, frame):
        """
        检测单帧图像中的目标
        参数:
            frame: 输入的视频帧（numpy数组格式）
        返回:
            detections: 检测结果列表，每个元素包含边界框、置信度、类别等信息
            inference_time: 推理耗时（秒）
        """
        try:
            # 复制原始图像，避免修改输入数据
            im0 = frame.copy()
            # 使用letterbox函数对图像进行缩放和填充，使其符合模型输入要求
            img = letterbox(im0, self.imgsz)[0]
            # 图像格式转换：BGR转RGB，HWC转CHW（高度-宽度-通道 转 通道-高度-宽度）
            img = img[:, :, ::-1].transpose(2, 0, 1)
            # 将numpy数组转换为PyTorch张量，并移到指定设备上
            img = torch.from_numpy(img.copy()).to(self.device)
            # 根据half参数选择数据类型：半精度(float16)或全精度(float32)
            img = img.half() if self.half else img.float()
            # 像素值归一化：从0-255范围转换到0.0-1.0范围
            img /= 255.0
            # 如果图像是3维的，在前面添加batch维度，变成4维张量(batch_size=1)
            if img.ndimension() == 3:
                img = img.unsqueeze(0)
            
            # 记录推理开始时间
            t1 = time_synchronized()
            # 推理阶段不需要构建计算图，使用 no_grad 降低显存占用
            with torch.no_grad():
                # 进行前向推理，augment=False表示不使用测试时增强
                pred = self.model_det(img, augment=False)[0]
                # 应用非极大值抑制(NMS)去除重复的检测框
                pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, classes=None, agnostic=False)
            # 记录推理结束时间
            t2 = time_synchronized()
            
            # 获取第一张图像的检测结果（batch_size=1）
            det = pred[0]
            
            # 初始化检测结果列表
            detections = []
            plate_strs = []
            
            # 如果检测到目标
            if det is not None and len(det):
                # 将检测框坐标从缩放后的图像尺寸映射回原图尺寸，并四舍五入
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                
                # 遍历每个检测结果
                for *xyxy, conf, cls in det:
                    # 获取置信度值
                    confidence_value = conf.item()
                    
                    # 仅当置信度大于0.92时才进一步处理
                    if confidence_value > 0.50:
                        # 提取边界框坐标并转换为整数
                        x1, y1, x2, y2 = [int(x) for x in xyxy]
                        
                        # 提取检测区域（车牌）
                        try:
                            # 确保坐标在图像范围内
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(im0.shape[1], x2), min(im0.shape[0], y2)
                            
                            # 提取检测区域
                            roi = im0[y1:y2, x1:x2]
                            
                            
                            # 计算拉普拉斯方差
                            if roi.size > 0:  # 确保ROI不为空
                                lap_var = variance_of_laplacian(roi)
                            else:
                                lap_var = 0
                                
                            # 只有当拉普拉斯方差大于900时才考虑此检测结果
                            if lap_var > self.lap_thres:
                                
                                # LPR 车牌字符识别
                                roi_resized = cv2.resize(roi, (94, 24))

                                roi_tensor = transform(roi_resized)
                                if isinstance(roi_tensor, np.ndarray):
                                    roi_tensor = torch.from_numpy(roi_tensor)

                                roi_tensor = roi_tensor.unsqueeze(0).to(self.device)

                                with torch.no_grad():
                                    preds = self.model_lpr(roi_tensor)
                                prebs = preds.cpu().detach().numpy()
                                # CTC 后处理
                                preb = prebs[0, :, :]
                                preb_label = [np.argmax(preb[:, j], axis=0) for j in range(preb.shape[1])]
                                no_repeat_blank_label = []
                                pre_c = preb_label[0]
                                if pre_c != len(CHARS) - 1:
                                    no_repeat_blank_label.append(pre_c)
                                for c in preb_label:
                                    if (pre_c == c) or (c == len(CHARS) - 1):
                                        if c == len(CHARS) - 1:
                                            pre_c = c
                                        continue
                                    no_repeat_blank_label.append(c)
                                    pre_c = c

                                # 车牌字符
                                plate_str = "".join([CHARS[i] for i in no_repeat_blank_label])
                                plate_strs.append(plate_str)

                                # 测试：在图像上绘制车牌文字，实地运行时可移除
                                label = f"{plate_str} {confidence_value:.2f}"
                                im1 = plot_one_box(xyxy, im0, label=label, line_thickness=3)
                                save_path = f"results/plate_{time.time():.0f}.jpg"
                                cv2.imwrite(save_path, im1)

                                # 计算边界框面积
                                area = (x2 - x1) * (y2 - y1)
                                
                                # 创建检测结果字典
                                detection = {
                                    'bbox': (x1, y1, x2, y2),           # 边界框坐标
                                    'confidence': confidence_value,      # 置信度
                                    'class': int(cls),                   # 类别索引
                                    'class_name': self.names[int(cls)],  # 类别名称
                                    'area': area,                        # 边界框面积
                                    'laplacian_var': lap_var             # 拉普拉斯方差
                                }
                                
                                # 添加到检测结果列表
                                detections.append(detection)
                                
                        except Exception as e:
                            print(f"计算拉普拉斯方差时出错: {e}")
                
            # 显式删除不再需要的张量和中间变量
            del img
            # 确保每个检测结果的张量都被释放
            if 'det' in locals():
                del det
            if 'pred' in locals():
                del pred
                
            # 返回检测结果和推理时间和车牌名称
            return detections, t2 - t1, plate_strs
            
        except Exception as e:
            # 如果检测过程中出现异常，打印错误信息并返回空结果
            print(f"检测出错: {e}")
            return [], 0
        finally:
            # 尝试清理GPU内存，防止长时间运行时内存泄漏
            if self.frame_count % 5 == 0:  # 每处理5帧清理一次内存，大幅提高频率
                clean_gpu_memory()
    
    def create_display_frame(self, video_frame):
        """创建带标题的显示帧"""
        # 将视频帧缩放到指定的视频显示区域
        video_resized = cv2.resize(video_frame, (self.display_width, self.video_height))
        
        # 创建完整的显示画布
        display_frame = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)
        
        # 设置标题区域背景为深蓝色
        display_frame[0:self.title_height, :] = (139, 69, 19)  # 深蓝色背景
        
        # 设置视频区域
        display_frame[self.title_height:, :] = video_resized
        
        # 添加标题文字
        title_text = "车牌变造检测系统"
        
        # 使用Pillow绘制中文标题
        pil_img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        try:
            if self.font:
                # 使用较大的字体作为标题
                title_font = ImageFont.truetype('fonts/simsun.ttc', 60)
            else:
                title_font = ImageFont.load_default()
        except:
            title_font = ImageFont.load_default()
        
        # 计算标题文字位置（居中）
        try:
            bbox = draw.textbbox((0, 0), title_text, font=title_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except:
            text_width, text_height = 400, 60
        
        title_x = (self.display_width - text_width) // 2
        title_y = (self.title_height - text_height) // 2
        
        # 绘制标题（白色文字）
        draw.text((title_x, title_y), title_text, font=title_font, fill=(255, 255, 255))
        
        # 转换回OpenCV格式
        display_frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        return display_frame
    
    def run_realtime(self, save_all=False, save_interval=1.0, show_preview=False):
        """
        启动实时检测模式
        参数:
            save_all: 保留参数兼容性，实际使用新的时间区间保存策略
            save_interval: 保留参数兼容性，实际使用3秒固定区间
            show_preview: 是否显示实时预览窗口，True=显示带检测框的视频窗口
        """
        # 打印程序启动信息
        print(f"=== 开始实时检测 ===")
        print(f"视频源: {self.video_url}")
        print(f"模型置信度阈值: {self.conf_thres}")
        print(f"结果筛选条件: 置信度 > {self.conf_thres} 且 拉普拉斯方差 > {self.lap_thres}")
        print(f"保存模式: 跟踪车辆，消失2秒后保存最佳帧")
        print(f"输出目录: {OUTPUT_DIR}")
        print("按 'q' 或 Ctrl+C 停止程序")
        print("-" * 50)
        
        # 创建视频捕获对象，连接到指定的视频源
        cap = cv2.VideoCapture(self.video_url)
        # 检查视频源是否成功打开
        if not cap.isOpened():
            print("无法打开视频流")
            return
        
        # 设置视频缓冲区大小为1，减少延迟（特别适用于实时流）
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # 初始化时间记录变量
        fps_counter = 0         # FPS计算用的帧计数器
        fps_start_time = time.time()  # FPS计算的起始时间
        
        try:
            # 主循环：持续读取视频帧并进行检测
            while True:
                # 从视频源读取一帧
                ret, frame = cap.read()
                # 检查是否成功读取到帧
                if not ret:
                    print("视频流读取结束")
                    break
                
                # 增加总帧数计数器
                self.frame_count += 1
                # 获取当前时间
                current_time = time.time()
                
                # 定期主动清理内存（每10秒）- 更频繁清理
                if current_time - self.last_memory_clean_time > 10:
                    print("执行定期内存清理...")
                    clean_gpu_memory()
                    self.last_memory_clean_time = current_time
                    
                    # 检查内存使用情况
                    if torch.cuda.is_available():
                        allocated = torch.cuda.memory_allocated() / 1024 / 1024
                        reserved = torch.cuda.memory_reserved() / 1024 / 1024
                        max_memory = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
                        usage_percent = (reserved / max_memory) * 100
                        print(f"CUDA内存使用: 分配={allocated:.1f}MB, 保留={reserved:.1f}MB, 总内存={max_memory:.1f}MB, 使用率={usage_percent:.1f}%")
                        
                        # 如果内存使用率超过80%，执行额外的强制清理
                        if usage_percent > 80:
                            print("⚠️ 内存使用率过高! 执行强制清理...")
                            # 执行多次清理，更彻底
                            clean_gpu_memory()
                            # 释放更多资源
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                            gc.collect()
                            
                        # 如果内存使用率超过90%，发出严重警告并更积极清理
                        if usage_percent > 90:
                            print("⚠️⚠️ 内存使用率危险! 尝试紧急释放资源...")
                            # 如果有临时缓存的帧，尝试释放
                            if hasattr(self, 'current_interval_frame') and self.current_interval_frame is not None:
                                # 制作一个简单的副本后释放原始资源
                                temp_frame = self.current_interval_frame.copy()
                                del self.current_interval_frame
                                self.current_interval_frame = temp_frame
                                del temp_frame
                            # 释放所有未使用变量
                            gc.collect(0)
                            gc.collect(1)
                            gc.collect(2)
                            torch.cuda.empty_cache()
                
                # 对当前帧进行目标检测
                detections, inference_time, plate_strs = self.detect_frame(frame)
                
                # 更新跟踪的车牌
                self.update_tracked_plates(frame, detections, plate_strs, current_time)

                # 检查并处理消失的车牌
                self.process_disappeared_plates(current_time)

                # 如果检测到目标
                if detections:
                    self.detection_count += 1
                
                # 显示实时预览（可选功能）
                if show_preview:
                    if os.name == 'posix':  # Linux/Unix系统
                        display = os.environ.get('DISPLAY')
                        if not display:
                            print("警告: 未检测到DISPLAY环境变量，禁用GUI显示")
                            show_preview = False
                        else:
                            # 尝试初始化一个测试窗口
                            try:
                                test_img = np.zeros((100, 100, 3), dtype=np.uint8)
                                cv2.namedWindow('test', cv2.WINDOW_NORMAL)
                                cv2.imshow('test', test_img)
                                cv2.waitKey(1)
                                cv2.destroyWindow('test')
                            except Exception as e:
                                print(f"GUI初始化失败: {e}")
                                show_preview = False
                    


                    # 复制当前帧用于显示
                    display_frame = frame.copy()
                    
                    # 绘制所有当前正在跟踪的车牌的最新边界框
                    for plate_str, track_data in self.tracked_plates.items():
                        if track_data['detections']:
                            # 获取最新的检测信息
                            last_det = track_data['detections'][-1]
                            x1, y1, x2, y2 = last_det['bbox']
                            confidence = last_det['confidence']
                            lap_var = last_det.get('laplacian_var', 0)
                            
                            # 绘制边界框和标签
                            label = f'{plate_str} C:{confidence:.2f} L:{lap_var:.0f}'
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(display_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # 创建带标题的完整显示帧
                    full_display_frame = self.create_display_frame(display_frame)
                    
                    # 在视频区域添加筛选说明（调整Y坐标考虑标题高度）
                    filter_text = f"Filter: Conf > {self.conf_thres} & Laplacian > {self.lap_thres}"
                    cv2.putText(full_display_frame, filter_text, (10, self.title_height + 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    # 显示当前跟踪信息
                    tracking_count = len(self.tracked_plates)
                    track_text = f"Tracking: {tracking_count}"
                    cv2.putText(full_display_frame, track_text, (10, self.title_height + 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # 在视频区域顶部显示统计信息
                    info_text = f"Frame: {self.frame_count} | Detections: {self.detection_count} | Saved: {self.saved_count}"
                    cv2.putText(full_display_frame, info_text, (10, self.title_height + 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # 创建窗口并设置大小
                    window_name = '车牌变造检测系统 - 实时检测'
                    if not hasattr(self, 'window_created'):
                        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                        cv2.resizeWindow(window_name, self.display_width, self.display_height)
                        self.window_created = True
                    cv2.imshow(window_name, full_display_frame)
                    

                    if self.popup_window.active_popup is not None:
                        if hasattr(self.popup_window, 'popup_start_time'):
                            if time.time() - self.popup_window.popup_start_time > self.popup_window.popup_duration:
                                try:
                                    cv2.destroyWindow(self.popup_window.active_popup)
                                    self.popup_window.active_popup = None
                                except:
                                    pass
                    # 检查是否按下'q'键退出
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n用户按下 'q' 退出，正在处理剩余数据...")
                        self.process_disappeared_plates(time.time(), force_process_all=True)
                        break
                
                # 计算并显示FPS（每30帧计算一次）
                fps_counter += 1
                if fps_counter % 30 == 0:  # 每30帧计算一次FPS
                    # 计算这30帧的总耗时
                    elapsed = time.time() - fps_start_time
                    # 计算FPS = 帧数 / 时间
                    fps = 30 / elapsed
                    
                    # 显示当前跟踪状态
                    tracking_count = len(self.tracked_plates)
                    print(f"FPS: {fps:.1f} | 当前跟踪: {tracking_count} | "
                          f"总帧数: {self.frame_count} | 检测数: {self.detection_count} | 已保存: {self.saved_count}")
                    
                    # 重置FPS计算的起始时间
                    fps_start_time = time.time()
                    
                    # 定期清理GPU内存
                    clean_gpu_memory()
                
        except KeyboardInterrupt:
            # 用户按Ctrl+C中断程序
            print("\n用户停止程序")
        except Exception as e:
            # 程序运行过程中出现异常
            print(f"\n程序出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 清理GPU内存
            clean_gpu_memory()
            
            # 程序结束时，处理所有仍在跟踪的车牌
            self.process_disappeared_plates(time.time(), force_process_all=True)
            
            # 无论程序如何退出，都要执行清理工作
            # 释放视频捕获资源
            cap.release()
            # 如果显示了预览窗口，关闭所有OpenCV窗口
            if show_preview:
                cv2.destroyAllWindows()
            
            # 打印最终统计结果
            print(f"\n=== 检测完成 ===")
            print(f"总帧数: {self.frame_count}")
            print(f"检测到目标的帧数: {self.detection_count}")
            print(f"保存的图片数: {self.saved_count}")
            if self.frame_count > 0:
                total_time = time.time() - fps_start_time
                print(f"运行时间: {total_time:.1f}秒")
            print(f"输出目录: {OUTPUT_DIR}")

    def update_tracked_plates(self, frame, detections, plate_strs, current_time):
        """更新被跟踪的车牌信息，增加相似度判断"""
        if not detections or not plate_strs:
            return

        for i, det in enumerate(detections):
            if i < len(plate_strs):
                plate_str = plate_strs[i]
                
                # 检查是否有相似的车牌已在跟踪
                found_similar = False
                for tracked_plate_str in self.tracked_plates.keys():
                    if self.is_similar_plate(plate_str, tracked_plate_str):
                        # 认为是同一个车牌，更新数据
                        self.tracked_plates[tracked_plate_str]['frames'].append(frame.copy())
                        self.tracked_plates[tracked_plate_str]['detections'].append(det)
                        self.tracked_plates[tracked_plate_str]['last_seen'] = current_time
                        found_similar = True
                        break # 跳出内层循环

                # 如果没有找到相似的，则作为新车牌开始跟踪
                if not found_similar:
                    self.tracked_plates[plate_str] = {
                        'frames': [frame.copy()],
                        'detections': [det],
                        'last_seen': current_time
                    }
                    print(f"新车牌出现，开始跟踪: {plate_str}")

    def is_similar_plate(self, s1, s2):
        """
        判断两个车牌号是否相似 (使用Levenshtein编辑距离)
        如果长度差大于2，或者编辑距离大于1，则认为不相似
        """
        if abs(len(s1) - len(s2)) > 2:
            return False

        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1,      # Deletion
                               dp[i][j - 1] + 1,      # Insertion
                               dp[i - 1][j - 1] + cost) # Substitution
        
        # 编辑距离小于等于1则认为是相似的
        return dp[m][n] <= 1


    def process_disappeared_plates(self, current_time, force_process_all=False):
        """处理消失超过2秒的车牌"""
        disappeared_plates = []
        for plate_str, data in self.tracked_plates.items():
            # 如果强制处理所有，或者车牌已消失超过2秒
            if force_process_all or (current_time - data['last_seen'] > 2.0):
                disappeared_plates.append(plate_str)

        for plate_str in disappeared_plates:
            print(f"车牌 '{plate_str}' 已消失，处理数据...")
            self.process_and_save_best_frame(plate_str)
            # 从跟踪字典中移除
            del self.tracked_plates[plate_str]
            print(f"已释放车牌 '{plate_str}' 的跟踪数据。")

    def process_and_save_best_frame(self, plate_str):
        """找到最佳帧，进行判断并保存，并显示弹窗"""
        plate_data = self.tracked_plates.get(plate_str)
        if not plate_data or not plate_data['detections']:
            return

        # 找到面积最大的检测作为关键帧
        best_detection_info = max(zip(plate_data['frames'], plate_data['detections']), 
                                  key=lambda item: item[1]['area'])
        
        best_frame, best_det = best_detection_info
        
        # 根据检测类别判定真/假: class_name == 'real' -> 真；其他(如 'fake') -> 假
        cls_name = best_det.get('class_name', '').lower()
        is_true_plate = cls_name in ('real', 'true', 'normal')
        result_text = "真" if is_true_plate else "假"
        
        # 使用Pillow在图像上绘制中文
        img_pil = Image.fromarray(cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 在右上角写上"真"或"假"
        if self.font:
            bbox = draw.textbbox((0, 0), result_text, font=self.font)
            text_width = bbox[2] - bbox[0]
            # 增大字体位置偏移量，避免文字被裁剪
            text_pos = (img_pil.width - text_width - 30, 30) # 30px padding
            # 添加白色描边使文字更清晰
            draw.text(text_pos, result_text, font=self.font, fill=(255, 0, 0), stroke_width=3, stroke_fill=(255, 255, 255))
        
        # 将Pillow图像转回OpenCV格式以便保存
        final_frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # 生成文件名并保存
        time_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
        area = best_det['area']
        conf = best_det['confidence']
        
        filename = f'{plate_str}_{time_str}_area_{area:.0f}_conf_{conf:.2f}_{result_text}.jpg'
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        cv2.imwrite(filepath, final_frame)
        self.saved_count += 1
        print(f"✓ 已保存关键帧: {os.path.basename(filepath)}")
        
        # 显示弹窗结果（5秒钟）
        self.popup_window.show_result(result_text, duration=5.0)


def main():
    """
    主函数 - 程序入口点
    配置参数并启动实时检测系统
    """
    # 打印程序标题
    print("=== YOLOv5 实时车牌检测系统 ===")
    
    # === 视频源配置 ===
    video_url = 0  # 本地摄像头设备索引，通常0表示默认摄像头
    # video_url = "rtsp://username:password@ip:port/stream"  # RTSP流示例，用于网络摄像头
    # video_url = "京A88831.mp4"  # 视频文件路径示例，用于处理本地视频文件
    # 在309行对车牌字符进行了测试，实地运行时可删除
    
    # === 检测参数配置 ===
    conf_thres = 0.7     # 模型检测的置信度阈值：0.5表示中等严格程度
                         # 注意：虽然模型检测阈值为0.5，但程序内部会筛选大于0.7置信度的结果进行保存
    lap_thres = 700	  # laplace
    iou_thres = 0.45     # NMS的IoU阈值，用于去除重复检测框，通常保持0.45
    device = ''          # 计算设备：''表示自动选择最佳设备，'cpu'强制使用CPU，'0'表示GPU0
    half = False         # 半精度推理：False使用FP32完整精度，True使用FP16半精度（更快但精度略降）
    
    # === 保存和显示配置 ===
    save_all = False     # 此参数在此脚本中已无效
    save_interval = 2.0  # 车辆消失的判断阈值（秒）
    show_preview = True  # 预览窗口：True=显示实时检测窗口，False=后台运行无界面
    
    try:
        # 创建实时检测器实例，传入所有配置参数
        detector = RealtimeDetector(
            video_url=video_url,        # 视频源
            conf_thres=conf_thres,      # 置信度阈值
            lap_thres=lap_thres,
            iou_thres=iou_thres,        # IoU阈值
            device=device,              # 计算设备
            half=half                   # 是否使用半精度
        )
        
        # 启动实时检测，传入运行参数
        detector.run_realtime(
            save_all=save_all,          # 保存策略
            save_interval=save_interval, # 保存间隔
            show_preview=show_preview   # 是否显示预览
        )
        
    except Exception as e:
        # 如果初始化过程中出现错误，打印错误信息和详细堆栈
        print(f"初始化失败: {e}")
        import traceback
        traceback.print_exc()


# Python程序入口点检查
# 只有直接运行此脚本时才会执行main函数，被import时不会执行
if __name__ == '__main__':
    main()