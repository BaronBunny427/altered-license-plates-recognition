# 导入计算机视觉库，用于图像和视频处理
import cv2
# 导入PyTorch深度学习框架
import torch
# 导入CUDA后端优化模块
import torch.backends.cudnn as cudnn
# 导入操作系统接口模块，用于文件路径操作
import os
# 导入时间模块，用于时间戳和性能计时
import time
# 导入系统特定的参数和函数
import sys
# 导入路径操作库，提供面向对象的路径接口
from pathlib import Path
# 导入垃圾回收模块，用于主动清理内存
import gc
from models.LPRNet import *
from utils.utils import *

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
        
        # 时间区间保存策略相关变量
        self.start_time = None      # 程序启动时间，用于计算时间区间
        self.current_interval_best = None  # 当前时间区间内的最佳检测结果
        self.current_interval_frame = None # 当前时间区间内最佳检测结果对应的帧
        
        # 内存监控相关变量
        self.last_memory_clean_time = time.time()  # 上次清理内存的时间
        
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
                
            # 返回检测结果和推理时间
            return detections, t2 - t1, plate_strs
            
        except Exception as e:
            # 如果检测过程中出现异常，打印错误信息并返回空结果
            print(f"检测出错: {e}")
            return [], 0
        finally:
            # 尝试清理GPU内存，防止长时间运行时内存泄漏
            if self.frame_count % 5 == 0:  # 每处理5帧清理一次内存，大幅提高频率
                clean_gpu_memory()
    
    def save_detection_interval(self, frame, detections, current_time, interval_duration=3.0):
        """
        基于时间区间的保存策略
        每个时间区间内只保存一张最佳检测结果（面积最大的）
        参数:
            frame: 原始视频帧
            detections: 当前帧的检测结果列表
            current_time: 当前时间戳
            interval_duration: 时间区间长度（秒），默认3秒
        返回:
            saved_filepath: 如果保存了图片则返回文件路径，否则返回None
            interval_changed: 是否进入了新的时间区间
        """
        # 如果这是第一次运行，记录启动时间
        if self.start_time is None:
            self.start_time = current_time
            print(f"检测启动时间: {time.strftime('%H:%M:%S', time.localtime(current_time))}")
        
        # 计算当前所属的时间区间（从0开始）
        elapsed_time = current_time - self.start_time
        current_interval = int(elapsed_time // interval_duration)
        
        # 检查是否进入了新的时间区间
        if not hasattr(self, 'last_interval'):
            self.last_interval = current_interval
            interval_changed = True
        else:
            interval_changed = (current_interval != self.last_interval)
        
        # 如果进入新的时间区间，保存上一个区间的最佳结果
        saved_filepath = None
        if interval_changed:
            if self.current_interval_best is not None:
                # 保存上一个区间的最佳检测结果
                saved_filepath = self._save_best_detection(
                    self.current_interval_frame, 
                    self.current_interval_best,
                    self.last_interval
                )
                if saved_filepath:
                    print(f"区间 {self.last_interval} (第{self.last_interval+1}个3秒) 最佳检测已保存")
                # 重置当前区间的最佳结果，释放内存
                if self.current_interval_frame is not None:
                    del self.current_interval_frame
                if self.current_interval_best is not None:
                    del self.current_interval_best
                self.current_interval_best = None
                self.current_interval_frame = None
            else:
                # 上一区间无检测结果，仅确保引用清理
                if getattr(self, 'current_interval_frame', None) is not None:
                    del self.current_interval_frame
                    self.current_interval_frame = None
            # 更新 last_interval 并清理显存
            self.last_interval = current_interval
            clean_gpu_memory()
        
        # 如果当前帧有检测结果，判断是否为当前区间的最佳结果
        if detections and len(detections) > 0:
            try:
                # 找到当前帧中面积最大的检测结果
                best_current = max(detections, key=lambda x: x.get('area', 0))
                
                # 检查最佳结果是否包含所有必要的键
                if 'area' in best_current and 'confidence' in best_current and 'class_name' in best_current:
                    # 如果当前区间还没有最佳结果，或者当前结果更好，则更新
                    update_best = (self.current_interval_best is None or 
                                  'best_detection' not in self.current_interval_best or
                                  'area' not in self.current_interval_best.get('best_detection', {}) or
                                  best_current['area'] > self.current_interval_best['best_detection']['area'])
                    
                    if update_best:
                        # 先删除旧的帧和检测结果，释放内存
                        if self.current_interval_frame is not None:
                            del self.current_interval_frame
                        if self.current_interval_best is not None:
                            del self.current_interval_best
                            
                        # 只保存必要的信息
                        self.current_interval_best = {
                            'detections': detections.copy(),  # 复制检测结果，避免引用
                            'best_detection': best_current.copy(),  # 复制最佳检测，避免引用
                            'timestamp': current_time
                        }
                        self.current_interval_frame = frame.copy()
                        
                        # 打印当前区间的最佳更新信息
                        lap_var = best_current.get('laplacian_var', 0)
                        print(f"区间 {current_interval}: 更新最佳检测 -> 面积:{best_current['area']:.0f}, "
                              f"置信度:{best_current['confidence']:.2f}, 拉普拉斯方差:{lap_var:.0f}, 类别:{best_current['class_name']}")
            except Exception as e:
                print(f"处理检测结果时出错: {e}")
                # 继续执行，不让程序因为这个错误终止
        
        return saved_filepath, interval_changed
    
    def _save_best_detection(self, frame, best_info, interval_index):
        """
        保存最佳检测结果到文件
        参数:
            frame: 视频帧
            best_info: 最佳检测信息字典
            interval_index: 时间区间索引
        返回:
            filepath: 保存的文件路径
        """
        try:
            # 验证参数有效性
            if frame is None or best_info is None:
                print("保存失败: 无效的参数")
                return None
            
            # 安全地获取检测信息
            if not all(key in best_info for key in ['detections', 'best_detection', 'timestamp']):
                print("保存失败: 检测信息不完整")
                return None
                
            detections = best_info['detections']
            best_detection = best_info['best_detection']
            timestamp = best_info['timestamp']
            
            # 验证best_detection信息完整性
            if not all(key in best_detection for key in ['area', 'confidence', 'class_name']):
                print("保存失败: 最佳检测信息不完整")
                return None
                
            # 生成文件名，包含区间信息
            time_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(timestamp))
            area = best_detection['area']
            conf = best_detection['confidence']
            class_name = best_detection['class_name']
            
            # 获取拉普拉斯方差，如果不存在则默认为0
            lap_var = best_detection.get('laplacian_var', 0)
            
            filename = f'interval_{interval_index:03d}_{time_str}_area_{area:.0f}_conf_{conf:.2f}_lap_{lap_var:.0f}_{class_name}.jpg'
            filepath = os.path.join(OUTPUT_DIR, filename)
            
            # 直接保存原始图像，不添加任何检测框或标签
            # 这是数据预处理步骤，保持图像原始状态
            cv2.imwrite(filepath, frame)
            # 增加保存计数器
            self.saved_count += 1
            
            return filepath
            
        except Exception as e:
            print(f"保存检测结果时出错: {e}")
            import traceback
            traceback.print_exc()
            return None
    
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
        # print(f"结果筛选条件: 置信度 > 0.92 且 拉普拉斯方差 > 900")
        print(f"结果筛选条件: 置信度 > {self.conf_thres} 且 拉普拉斯方差 > {self.lap_thres}")
        print(f"保存模式: 每3秒区间保存最佳检测结果")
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
                detections, inference_time, plate_name = self.detect_frame(frame)
                # 后续如果输出plate_name是由于中文字符出现编码问题，采用/fonts/simsun.ttc
                
                # 如果检测到目标
                if detections:
                    try:
                        # 增加检测计数器
                        self.detection_count += 1
                        
                        # 使用新的时间区间保存策略
                        # 创建帧的副本只用于保存，避免长期持有引用
                        frame_for_save = None
                        try:
                            frame_for_save = frame.copy() if detections else None
                            saved_filepath, interval_changed = self.save_detection_interval(
                                frame_for_save, detections, current_time, interval_duration=3.0
                            )
                        finally:
                            # 确保无论如何都释放临时帧
                            if frame_for_save is not None:
                                del frame_for_save
                        
                        # 如果保存了文件，打印保存信息
                        if saved_filepath:
                            print(f"✓ 已保存: {os.path.basename(saved_filepath)}")
                            
                        # 只有在不需要预览时才释放 detections，避免后面 show_preview 访问时报 UnboundLocalError
                        if not show_preview:
                            del detections
                            detections = []  # 保证变量仍然存在
                    except Exception as e:
                        print(f"处理检测结果时出错: {e}")
                        # 打印异常堆栈但不终止程序
                        import traceback
                        traceback.print_exc()
                        # 发生错误时也清理内存
                        clean_gpu_memory()
                
                # 显示实时预览（可选功能）
                if show_preview:
                    # 复制当前帧用于显示
                    display_frame = frame.copy()
                    
                    # 在显示帧上绘制所有检测框
                    # 如果前面释放过，保证有一个空列表
                    if 'detections' not in locals() or detections is None:
                        detections = []
                    for det in detections:
                        # 提取边界框坐标和检测信息
                        x1, y1, x2, y2 = det['bbox']
                        confidence = det['confidence']
                        class_name = det['class_name']
                        
                        # 绘制绿色边界框（因为此处显示的检测结果都已通过0.7置信度筛选）
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        # 获取拉普拉斯方差（如果存在）
                        lap_var = det.get('laplacian_var', 0)
                        
                        # 构造并绘制标签（类别名称 + 置信度 + 拉普拉斯方差）
                        label = f'{class_name} {confidence:.2f} Lap:{lap_var:.0f}'
                        cv2.putText(display_frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # 在预览窗口添加筛选说明
                    filter_text = "筛选: 置信度 > 0.92 且 拉普拉斯方差 > 900"
                    cv2.putText(display_frame, filter_text, (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    # 显示当前时间区间信息
                    if hasattr(self, 'start_time') and self.start_time is not None:
                        elapsed = current_time - self.start_time
                        current_interval = int(elapsed // 3.0)
                        remaining = 3.0 - (elapsed % 3.0)
                        interval_text = f"区间 {current_interval+1} | 剩余: {remaining:.1f}s"
                        cv2.putText(display_frame, interval_text, (10, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # 在图像顶部显示统计信息
                    info_text = f"Frame: {self.frame_count} | Detections: {self.detection_count} | Saved: {self.saved_count}"
                    cv2.putText(display_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # 显示预览窗口
                    cv2.imshow('Real-time Detection - Interval Mode', display_frame)
                    
                    # 检查是否按下'q'键退出
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # 计算并显示FPS（每30帧计算一次）
                fps_counter += 1
                if fps_counter % 30 == 0:  # 每30帧计算一次FPS
                    # 计算这30帧的总耗时
                    elapsed = time.time() - fps_start_time
                    # 计算FPS = 帧数 / 时间
                    fps = 30 / elapsed
                    
                    # 显示当前时间区间状态
                    if hasattr(self, 'start_time') and self.start_time is not None:
                        total_elapsed = current_time - self.start_time
                        current_interval = int(total_elapsed // 3.0)
                        print(f"FPS: {fps:.1f} | 当前区间: {current_interval+1} | "
                              f"总帧数: {self.frame_count} | 检测数: {self.detection_count} | 已保存: {self.saved_count}")
                    else:
                        print(f"FPS: {fps:.1f} | 总帧数: {self.frame_count} | 检测数: {self.detection_count} | 已保存: {self.saved_count}")
                    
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
            
            # 保存最后一个区间的最佳结果（如果有的话）
            if (hasattr(self, 'current_interval_best') and 
                self.current_interval_best is not None):
                current_time = time.time()
                if self.start_time is not None:
                    elapsed_time = current_time - self.start_time
                    final_interval = int(elapsed_time // 3.0)
                    saved_filepath = self._save_best_detection(
                        self.current_interval_frame, 
                        self.current_interval_best,
                        final_interval
                    )
                    if saved_filepath:
                        print(f"✓ 最终区间 {final_interval+1} 最佳检测已保存: {os.path.basename(saved_filepath)}")
            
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
            if hasattr(self, 'start_time') and self.start_time is not None:
                total_time = time.time() - self.start_time
                total_intervals = int(total_time // 3.0) + 1
                print(f"运行时间: {total_time:.1f}秒 ({total_intervals}个3秒区间)")
            print(f"输出目录: {OUTPUT_DIR}")


def main():
    """
    主函数 - 程序入口点
    配置参数并启动实时检测系统
    """
    # 打印程序标题
    print("=== YOLOv5 实时车牌检测系统 ===")
    
    # === 视频源配置 ===
    # video_url = 0  # 本地摄像头设备索引，通常0表示默认摄像头
    # video_url = "rtsp://username:password@ip:port/stream"  # RTSP流示例，用于网络摄像头
    video_url = "京A88831.mp4"  # 视频文件路径示例，用于处理本地视频文件
    # 在309行对车牌字符进行了测试，实地运行时可删除
    
    # === 检测参数配置 ===
    conf_thres = 0.8     # 模型检测的置信度阈值：0.5表示中等严格程度
                         # 注意：虽然模型检测阈值为0.5，但程序内部会筛选大于0.7置信度的结果进行保存
    lap_thres = 700	  # laplace
    iou_thres = 0.45     # NMS的IoU阈值，用于去除重复检测框，通常保持0.45
    device = ''          # 计算设备：''表示自动选择最佳设备，'cpu'强制使用CPU，'0'表示GPU0
    half = False         # 半精度推理：False使用FP32完整精度，True使用FP16半精度（更快但精度略降）
    
    # === 保存和显示配置 ===
    save_all = False     # 保留参数兼容性，实际使用时间区间保存策略
    save_interval = 3.0  # 保留参数兼容性，实际使用3秒固定区间
    show_preview = False  # 预览窗口：True=显示实时检测窗口，False=后台运行无界面
    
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
