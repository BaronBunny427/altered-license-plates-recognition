# 导入计算机视觉库，用于图像和视频处理
import cv2
# 导入PyTorch深度学习框架
import torch
# 导入CUDA后端优化模块
import torch.backends.cudnn as cudnn
# 导入时间模块，用于时间戳和性能计时
import time
# 添加numpy导入
import numpy as np
from models.LPRNet import *
from utils.utils import *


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
# 从utils_808.tools导入工具函数：
# - variance_of_laplacian: 计算图像的拉普拉斯方差，用于评估图像清晰度
# - clean_gpu_memory: 更彻底地清理GPU内存，防止CUDA OOM错误
from utils_808.tools import variance_of_laplacian, clean_gpu_memory
# 从utils_808.load导入加载函数load_model
from utils_808.load import load_model

class Detector:
    """
    检测器类
    负责后端目标检测
    """
    def __init__(self, conf_thres=0.8, lap_thres=500, iou_thres=0.45, device='', half=False):
        """
        初始化检测器
        参数:
            conf_thres: 置信度阈值，低于此值的检测结果将被过滤
            iou_thres: NMS的IoU阈值，用于去除重复检测框
            device: 计算设备
            half: 是否使用半精度推理
        """
        # 保存置信度阈值
        self.conf_thres = conf_thres
        # laplace thres
        self.lap_thres = lap_thres
        # 保存IoU阈值
        self.iou_thres = iou_thres
        
        # 加载YOLOv5模型，只在初始化时加载一次，提高效率
        print('正在加载YOLOv5模型...')
        self.model_det, self.model_lpr, self.device, self.half, self.stride, self.imgsz, self.names = load_model(device, half)
        print('模型加载完成')
        
        # 新的跟踪逻辑所需的数据结构
        # 字典，键为车牌号，值为该车牌的数据
        self.tracked_plates = {}

    def detect_frame(self, frame, frame_count):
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
            if frame_count % 5 == 0:  # 每处理5帧清理一次内存，大幅提高频率
                clean_gpu_memory()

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