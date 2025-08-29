# 导入操作系统接口模块，用于文件路径操作
import os
# 导入计算机视觉库，用于图像和视频处理
import cv2
# 导入PyTorch深度学习框架
import torch
# 导入CUDA后端优化模块
import torch.backends.cudnn as cudnn
# 导入时间模块，用于时间戳和性能计时
import time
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


# 从utils_808.tools导入工具函数：
# - variance_of_laplacian: 计算图像的拉普拉斯方差，用于评估图像清晰度
# - clean_gpu_memory: 更彻底地清理GPU内存，防止CUDA OOM错误
from utils_808.tools import variance_of_laplacian, clean_gpu_memory, play_mp3
# 从utils_808.detector导入检测器类
from utils_808.detector import Detector


# 检测结果输出目录，所有保存的图片将存储在这里
OUTPUT_DIR = 'realtime_output'
# 顶部标题区域设置
TITLE_HEIGHT = 120  # 标题区域高度
SYSTEM_TITLE = "变 造 车 牌 示 警 系 统"  # 系统标题


class Dashboard:

    """主控制面板类，整合三个显示区域"""

    def __init__(self):
        # 创建主窗口，增加高度以容纳顶部标题
        self.window_name = 'Fake License Plate Detection System'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        # 原窗口大小1800x900，增加标题高度，变为1800x(900 + TITLE_HEIGHT)
        cv2.resizeWindow(self.window_name, 1800, 900 + TITLE_HEIGHT)
        
        # 初始化历史记录
        self.history = []
        self.last_result = None
        self.last_plate_img = None
        self.current_status = "待检测"
        
        # 加载字体，使用加粗字体
        try:
            # 尝试加载支持加粗的中文字体
            self.title_font = ImageFont.truetype('fonts/simsunbd.ttc', 54)  # 系统标题、面板标题
            self.normal_font = ImageFont.truetype('fonts/simsunbd.ttc', 36)  # 状态、结果文本
            self.small_font = ImageFont.truetype('fonts/simsunbd.ttc', 30)   # 时间、统计文本
        except:
            try:
                # 备选方案：普通宋体
                self.title_font = ImageFont.truetype('fonts/simsun.ttc', 54)
                self.normal_font = ImageFont.truetype('fonts/simsun.ttc', 36)
                self.small_font = ImageFont.truetype('fonts/simsun.ttc', 30)
            except:
                # 最后使用默认字体
                self.title_font = ImageFont.load_default(size=54)
                self.normal_font = ImageFont.load_default(size=36)
                self.small_font = ImageFont.load_default(size=30)
        
        # 颜色定义
        self.colors = {
            'background': (112, 0,0),
            'panel': (255, 255, 255),
            'border': (110, 110, 110),
            'title': (60, 60, 60),
            'text': (80, 80, 80),
            'highlight': (41, 128, 185),
            'success': (46, 204, 113),
            'warning': (241, 196, 15),
            'danger': (231, 76, 60),
            'neutral': (149, 165, 166),
            'title_bg': (50, 50, 100)  # 标题背景色
        }
    
    def draw_title(self, img):
        """绘制顶部标题区域"""
        title_width = img.shape[1]  # 标题宽度等于窗口宽度
        
        # 绘制标题背景
        cv2.rectangle(img, (0, 0), (title_width, TITLE_HEIGHT), self.colors['title_bg'], -1)
        
        # 绘制标题文字
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        try:
            bbox = draw.textbbox((0, 0), SYSTEM_TITLE, font=self.title_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except:
            text_width = 600
            text_height = 90
            
        text_x = (title_width - text_width) // 2
        text_y = (TITLE_HEIGHT - text_height) // 2
        draw.text((text_x, text_y), SYSTEM_TITLE, font=self.title_font, fill=(255, 255, 255))
        
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    def update_history(self, result, plate_str, plate_img):
        """更新历史记录"""
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        self.history.append({
            "time": current_time, 
            "result": result, 
            "plate": plate_str,
            "image": plate_img.copy() if plate_img is not None else None
        })
        
        # 只保留最近3条记录
        if len(self.history) > 3:
            self.history = self.history[-5:]
        
        # 更新最新结果
        self.last_result = result
        self.last_plate_img = plate_img.copy() if plate_img is not None else None
    
    def update_status(self, status, has_detection=False):
        """更新当前状态"""
        self.current_status = status
        self.has_detection = has_detection
    
    def draw_panel(self, img, x, y, width, height, title=None, border_radius=10):
        """绘制一个带圆角的面板"""
        # 绘制面板背景
        cv2.rectangle(img, (x, y), (x+width, y+height), self.colors['panel'], -1)
        
        # 绘制边框
        cv2.rectangle(img, (x, y), (x+width, y+height), self.colors['border'], 2)
        
        # 绘制标题
        if title:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            
            # 计算标题位置
            try:
                bbox = draw.textbbox((0, 0), title, font=self.title_font)
                text_width = bbox[2] - bbox[0]
            except:
                text_width = 300
            
            title_x = x + (width - text_width) // 2
            draw.text((title_x, y + 25), title, font=self.title_font, fill=self.colors['title'])
            
            # 绘制标题分隔线
            draw.line([(x + 20, y + 90), (x + width - 20, y + 90)], fill=self.colors['border'], width=3)
            
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        return img, y + 100  # 返回更新后的y位置
    
    def draw_history_panel(self, img):
        """绘制历史记录面板"""
        x, y = 30, 30 + TITLE_HEIGHT
        width, height = 500, 840
        
        # 绘制面板
        img, content_y = self.draw_panel(img, x, y, width, height, "历史检测记录")
        
        # 如果没有历史记录
        if not self.history:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            draw.text((x + 120, y + height//2), "暂无历史记录", font=self.normal_font, fill=self.colors['neutral'])
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            return img
        
        # 绘制历史记录
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        for i, record in enumerate(self.history):
            record_y = content_y + i * 180
            
            # 绘制记录背景
            if i % 2 == 0:
                cv2.rectangle(img, (x+10, record_y), (x+width-10, record_y+170), (245, 245, 245), -1)
            
            # 绘制时间和结果
            time_text = f"时间: {record['time']}"
            result_text = f"结果: {record['result']}"
            plate_text = f"车牌: {record['plate']}"
            
            # 设置结果颜色
            result_color = self.colors['success'] if record['result'] == "真" else self.colors['danger']
            
            draw.text((x+20, record_y+20), time_text, font=self.small_font, fill=self.colors['text'])
            draw.text((x+20, record_y+60), result_text, font=self.normal_font, fill=result_color)
            draw.text((x+20, record_y+100), plate_text, font=self.small_font, fill=self.colors['text'])
            
            # 如果有图像，绘制缩略图
            if record['image'] is not None:
                # 调整缩略图尺寸以适应目标区域
                thumb_img = cv2.resize(record['image'], (120, 60))  # 减小高度，修复溢出
                # 计算放置位置，确保不超出面板
                img[record_y+100:record_y+160, x+width-140:x+width-20] = thumb_img
        
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img
    
    def draw_monitor_panel(self, img, video_frame):
        """绘制监控画面面板"""
        x, y = 560, 30 + TITLE_HEIGHT
        width, height = 700, 600
        
        # 绘制面板
        img, content_y = self.draw_panel(img, x, y, width, height, "实时监控画面")
        
        # 调整视频帧大小以适应面板
        if video_frame is not None:
            frame_resized = cv2.resize(video_frame, (width - 40, height - 100))
            img[content_y:content_y+frame_resized.shape[0], x+20:x+20+frame_resized.shape[1]] = frame_resized
        
        return img
    
    def draw_status_panel(self, img):
        """绘制状态面板，向下平移以适应顶部标题"""
        # 原坐标(560, 650)，向下平移标题高度
        x, y = 560, 650 + TITLE_HEIGHT
        width, height = 700, 220
        
        # 绘制面板
        img, content_y = self.draw_panel(img, x, y, width, height, "检测状态")
        
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # 绘制状态信息（文字加粗）
        status_color = self.colors['highlight']
        if self.current_status == "检测到真车牌":
            status_color = self.colors['success']
        elif self.current_status == "检测到假车牌":
            status_color = self.colors['danger']
        
        draw.text((x+20, content_y), "当前状态:", font=self.normal_font, fill=self.colors['text'])
        draw.text((x+180, content_y), self.current_status, font=self.normal_font, fill=status_color)
        
        # 绘制最新结果（文字加粗）
        if self.last_result:
            result_text = f"最新结果: {self.last_result}"
            result_color = self.colors['success'] if self.last_result == "真" else self.colors['danger']
            draw.text((x+20, content_y+40), result_text, font=self.normal_font, fill=result_color)
            
            # 绘制最新图像
            if self.last_plate_img is not None:
                thumb_img = cv2.resize(self.last_plate_img, (200, 80))
                img[content_y+70:content_y+190, x+width-220:x+width-20] = thumb_img
        
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img
        
        # 绘制最新结果
        if self.last_result:
            result_text = f"最新结果: {self.last_result}"
            result_color = self.colors['success'] if self.last_result == "真" else self.colors['danger']
            draw.text((x+20, content_y+60), result_text, font=self.normal_font, fill=result_color)
            
            # 绘制最新图像 - 修复尺寸不匹配问题
            if self.last_plate_img is not None:
                # 调整缩略图尺寸，确保与目标区域匹配
                thumb_height = 110  # 目标区域高度
                thumb_width = 200   # 目标区域宽度
                thumb_img = cv2.resize(self.last_plate_img, (thumb_width, thumb_height))
                
                # 计算放置位置，确保不超出面板边界
                start_y = content_y + 100
                end_y = start_y + thumb_height
                start_x = x + width - 220
                end_x = start_x + thumb_width
                
                # 检查是否超出面板范围，如果超出则调整位置
                if end_y > y + height:
                    start_y = y + height - thumb_height - 10  # 留出20px边距
                
                img[start_y:end_y, start_x:end_x] = thumb_img
        
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img
    
    def draw_result_panel(self, img):
        """绘制结果面板"""
        x, y = 1280, 30 + TITLE_HEIGHT
        width, height = 500, 840
        
        # 绘制面板
        img, content_y = self.draw_panel(img, x, y, width, height, "检测结果详情")
        
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        if self.last_result:
            # 绘制大号结果
            try:
                # 根据结果选择图片
                if self.last_result == "真":
                    result_image = Image.open("figures/fig1.jpg")
                else:
                    result_image = Image.open("figures/fig2.jpg")
        
                # 调整图片大小
                result_image = result_image.resize((480, 250))
        
                # 计算图片位置（居中显示）
                img_x = x + (width - result_image.width) // 2
                img_y = content_y + 30
        
                # 将图片粘贴到画布上
                pil_img.paste(result_image, (img_x, img_y))
        
            except Exception as e:
                print(f"加载结果图片失败: {e}")
                # 出错时回退到文字显示
                result_text = "真车牌" if self.last_result == "真" else "假车牌"
                result_color = self.colors['success'] if self.last_result == "真" else self.colors['danger']
        
                try:
                    bbox = draw.textbbox((0, 0), result_text, font=self.title_font)
                    text_width = bbox[2] - bbox[0]
                except:
                    text_width = 300
                
                result_x = x + (width - text_width) // 2
                draw.text((result_x, content_y+50), result_text, font=self.title_font, fill=result_color)

            
            # 绘制说明文本
            if self.last_result == "真":
                info_text = "系统判断该车牌为真实车牌"
            else:
                info_text = "系统检测到疑似变造车牌"
                
            draw.text((x+20, content_y+450), info_text, font=self.normal_font, fill=self.colors['text'])
            
            # 绘制统计信息
            stats_y = content_y + 500
            draw.text((x+20, stats_y), "系统统计:", font=self.normal_font, fill=self.colors['title'])
            draw.text((x+20, stats_y+50), f"总检测次数: {len(self.history)}", font=self.small_font, fill=self.colors['text'])
            
            true_count = sum(1 for r in self.history if r['result'] == "真")
            false_count = len(self.history) - true_count
            
            draw.text((x+20, stats_y+100), f"真实车牌: {true_count}", font=self.small_font, fill=self.colors['success'])
            draw.text((x+20, stats_y+150), f"疑似变造: {false_count}", font=self.small_font, fill=self.colors['danger'])
        else:
            # 没有结果时的显示
            draw.text((x+100, content_y+100), "暂无检测结果", font=self.normal_font, fill=self.colors['neutral'])
            draw.text((x+80, content_y+160), "等待车辆经过...", font=self.small_font, fill=self.colors['text'])
        
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img
    
    def update_display(self, video_frame):
        """更新整个显示界面"""
        # 创建背景，增加高度以容纳顶部标题
        dashboard = np.full((900 + TITLE_HEIGHT, 1800, 3), self.colors['background'], dtype=np.uint8)
        
        # 绘制顶部标题
        dashboard = self.draw_title(dashboard)
        
        # 绘制各个面板
        dashboard = self.draw_history_panel(dashboard)
        dashboard = self.draw_monitor_panel(dashboard, video_frame)
        dashboard = self.draw_status_panel(dashboard)
        dashboard = self.draw_result_panel(dashboard)
        
        # 显示界面
        cv2.imshow(self.window_name, dashboard)


class RealtimeDetector:

    """
    实时检测器类
    负责实时读取视频流，前端展示, 并保存检测结果
    """
    
    def __init__(self, video_url, conf_thres=0.8, lap_thres=500, iou_thres=0.45, device='', half=False):
        """初始化实时检测器"""
        # 初始化检测器
        self.detector = Detector(conf_thres, lap_thres, iou_thres, device, half)
        # 保存视频源地址
        self.video_url = video_url
        # 保存置信度阈值
        self.conf_thres = conf_thres
        # laplace thres
        self.lap_thres = lap_thres
        # 保存IoU阈值
        self.iou_thres = iou_thres

        # 创建输出目录
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 初始化统计计数器
        self.frame_count = 0        # 处理的总帧数
        self.detection_count = 0    # 检测到目标的帧数
        self.saved_count = 0        # 保存的图片数量

        # 中文字符字体设置
        font_path = 'fonts/simsunbd.ttc'  # 加粗宋体
        if not os.path.exists(font_path):
            font_path = 'fonts/simsun.ttc'  # 备选：普通宋体
        if os.path.exists(font_path):
            self.font = ImageFont.truetype(font_path, 120)  # 加大字号
        else:
            print(f"警告: 字体文件未找到 at '{font_path}'. 将无法绘制中文。")
            self.font = None

        # 内存监控相关变量
        self.last_memory_clean_time = time.time()  # 上次清理内存的时间
        
        # 初始化仪表盘
        self.dashboard = Dashboard()
        
        # 显示窗口的尺寸设置
        self.display_width = 600   
        self.display_height = 700 + TITLE_HEIGHT
        self.title_height = 120     
        self.video_height = 580    
    
    def run_realtime(self, save_all=False, save_interval=1.0, show_preview=True):
        """启动实时检测模式"""
        # 打印程序启动信息
        print(f"=== 开始实时检测 ===")
        print(f"视频源: {self.video_url}")
        print(f"模型置信度阈值: {self.conf_thres}")
        print(f"结果筛选条件: 置信度 > {self.conf_thres} 且 拉普拉斯方差 > {self.lap_thres}")
        print(f"保存模式: 跟踪车辆，消失2秒后保存最佳帧")
        print(f"输出目录: {OUTPUT_DIR}")
        print("按 'q' 或 Ctrl+C 停止程序")
        print("-" * 50)
        
        # 创建视频捕获对象
        video_source = self.video_url
        if isinstance(video_source, str) and not str(video_source).lower().startswith(('rtsp://','http://','https://')):
            abs_path = os.path.abspath(video_source)
            if not os.path.exists(abs_path):
                print(f"无法找到视频文件: {abs_path}")
            else:
                video_source = abs_path
        # Windows 才使用 CAP_DSHOW
        if os.name == 'nt':
            cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(video_source)
        # 检查视频源是否成功打开
        if not cap.isOpened():
            print(f"无法打开视频流/文件: {video_source}")
            print("排查建议: 1) 确认路径正确 2) 确认有读权限 3) ffmpeg 支持已编译进 OpenCV 4) 文件未被占用")
            return
        
        # 设置视频分辨率
        ret = cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        ret = cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
        # 设置视频缓冲区大小为1，减少延迟
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # 初始化时间记录变量
        fps_counter = 0         
        fps_start_time = time.time()
        
        try:
            # 主循环：持续读取视频帧并进行检测
            while True:
                # 从视频源读取一帧
                ret, frame = cap.read()
                if not ret:
                    print("视频流读取结束")
                    break
                
                # 增加总帧数计数器
                self.frame_count += 1
                # 获取当前时间
                current_time = time.time()
                
                # 定期主动清理内存（每10秒）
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
                            clean_gpu_memory()
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                            gc.collect()
                            
                        # 如果内存使用率超过90%，发出严重警告并更积极清理
                        if usage_percent > 90:
                            print("⚠️⚠️ 内存使用率危险! 尝试紧急释放资源...")
                            if hasattr(self, 'current_interval_frame') and self.current_interval_frame is not None:
                                temp_frame = self.current_interval_frame.copy()
                                del self.current_interval_frame
                                self.current_interval_frame = temp_frame
                                del temp_frame
                            gc.collect(0)
                            gc.collect(1)
                            gc.collect(2)
                            torch.cuda.empty_cache()
                
                # 对当前帧进行目标检测
                detections, inference_time, plate_strs = self.detector.detect_frame(frame, self.frame_count)
                
                # 更新跟踪的车牌
                self.detector.update_tracked_plates(frame, detections, plate_strs, current_time)

                # 检查并处理消失的车牌
                self.process_disappeared_plates(current_time)

                # 如果检测到目标
                if detections:
                    self.detection_count += 1
                    self.dashboard.update_status("检测中...", True)
                else:
                    self.dashboard.update_status("待检测", False)
                
                # 显示实时预览
                if show_preview:
                    if os.name == 'posix':  # Linux/Unix系统
                        display = os.environ.get('DISPLAY')
                        if not display:
                            print("警告: 未检测到DISPLAY环境变量，禁用GUI显示")
                            show_preview = False
                        else:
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
                    for plate_str, track_data in self.detector.tracked_plates.items():
                        if track_data['detections']:
                            # 获取最新的检测信息
                            last_det = track_data['detections'][-1]
                            x1, y1, x2, y2 = last_det['bbox']
                            confidence = last_det['confidence']
                            lap_var = last_det.get('laplacian_var', 0)
                            
                            # 绘制边界框和标签
                            label = f'{plate_str} C:{confidence:.2f} L:{lap_var:.0f}'
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                            cv2.putText(display_frame, label, (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3)


                    # 更新仪表盘显示
                    self.dashboard.update_display(display_frame)
                    
                    # 检查是否按下'q'键退出
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n用户按下 'q' 退出，正在处理剩余数据...")
                        self.process_disappeared_plates(time.time(), force_process_all=True)
                        break
                
                # 计算并显示FPS（每30帧计算一次）
                fps_counter += 1
                if fps_counter % 30 == 0:
                    elapsed = time.time() - fps_start_time
                    fps = 30 / elapsed
                    
                    tracking_count = len(self.detector.tracked_plates)
                    print(f"FPS: {fps:.1f} | 当前跟踪: {tracking_count} | "
                          f"总帧数: {self.frame_count} | 检测数: {self.detection_count} | 已保存: {self.saved_count}")
                    
                    fps_start_time = time.time()
                    clean_gpu_memory()
                
        except KeyboardInterrupt:
            print("\n用户停止程序")
        except Exception as e:
            print(f"\n程序出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            clean_gpu_memory()
            self.process_disappeared_plates(time.time(), force_process_all=True)
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()
            
            print(f"\n=== 检测完成 ===")
            print(f"总帧数: {self.frame_count}")
            print(f"检测到目标的帧数: {self.detection_count}")
            print(f"保存的图片数: {self.saved_count}")
            if self.frame_count > 0:
                total_time = time.time() - fps_start_time
                print(f"运行时间: {total_time:.1f}秒")
            print(f"输出目录: {OUTPUT_DIR}")



    def process_disappeared_plates(self, current_time, force_process_all=False):
        """处理消失超过2秒的车牌"""
        disappeared_plates = []
        for plate_str, data in self.detector.tracked_plates.items():
            if force_process_all or (current_time - data['last_seen'] > 2.0):
                disappeared_plates.append(plate_str)


        for plate_str in disappeared_plates:
            print(f"车牌 '{plate_str}' 已消失，处理数据...")
            self.process_and_save_best_frame(plate_str)
            del self.detector.tracked_plates[plate_str]
            print(f"已释放车牌 '{plate_str}' 的跟踪数据。")


    def process_and_save_best_frame(self, plate_str):
        """找到最佳帧，进行判断并保存，并更新仪表盘"""
        plate_data = self.detector.tracked_plates.get(plate_str)
        if not plate_data or not plate_data['detections']:
            return
        
        # 判定逻辑
        FAKE_CONF_THRES = 0.75

        frame_det_pairs = list(zip(plate_data['frames'], plate_data['detections']))
        frame_det_pairs.sort(key=lambda x: (x[1].get('area', 0.0), x[1].get('confidence', 0.0)), reverse=True)

        top3_pairs = frame_det_pairs[:3]

        def is_fake(det):
            cls_name = det.get('class_name', '').lower()
            return cls_name not in ('real', 'true', 'normal')

        top3_status = [
            {
                'idx': i,
                'class_name': det.get('class_name', ''),
                'confidence': det.get('confidence', 0.0),
                'is_fake': is_fake(det)
            }
            for i, (frm, det) in enumerate(top3_pairs)
        ]

        all_three_fake_high_conf = (
            len(top3_pairs) == 3 and all(s['is_fake'] and s['confidence'] > FAKE_CONF_THRES for s in top3_status)
        )

        if all_three_fake_high_conf:
            result_text = "假"
            status_text = "检测到假车牌"
        else:
            result_text = "真"
            status_text = "检测到真车牌"

        best_frame, best_det = top3_pairs[0]

        try:
            result_text_eng = 'real' if result_text=='真' else 'fake'
            print(f"[判定] 车牌 {plate_str} Top3 判定: {top3_status} => 结果: {result_text_eng}")
        except Exception:
            pass
        
        # 绘制中文结果
        img_pil = Image.fromarray(cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        if self.font:
            bbox = draw.textbbox((0, 0), result_text, font=self.font)
            text_width = bbox[2] - bbox[0]
            text_pos = (img_pil.width - text_width - 50, 50)
            draw.text(text_pos, result_text, font=self.font, fill=(255, 0, 0), stroke_width=5, stroke_fill=(255, 255, 255))
        
        final_frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # 保存图片
        time_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
        area = best_det['area']
        conf = best_det['confidence']
        top3_flags = ''.join(['F' if s['is_fake'] else 'T' for s in top3_status])
        filename = f'{plate_str[1:]}_{time_str}_area_{area:.0f}_conf_{int(100*conf)}_top3{top3_flags}_{result_text_eng}.jpg'
        filepath = os.path.join(OUTPUT_DIR, filename)
        try:
            cv2.imwrite(filepath, final_frame)
        except:
            print("未保存成功")
        self.saved_count += 1
        print(f"✓ 已保存关键帧: {filepath}")
        
        # 更新仪表盘
        self.dashboard.update_history(result_text, plate_str, best_frame)
        self.dashboard.update_status(status_text, True)

