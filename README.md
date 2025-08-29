# YOLOv5 实时车牌检测系统 - 完整部署指南

## 📋 项目概述

本项目是基于YOLOv5的实时车牌检测系统，专门用于从视频流中检测和保存车牌图像。系统采用时间区间保存策略，每3秒保存一张最佳检测结果，适用于数据预处理和实时监控场景。

### 🎯 主要功能
- **实时检测**: 支持摄像头、视频文件、RTSP流等多种视频源
- **智能保存**: 每3秒区间自动选择并保存最佳检测结果
- **GPU加速**: 支持CUDA加速推理，显著提升处理速度
- **实时预览**: 可选的实时检测预览窗口
- **原始保存**: 保存纯净的原始图像，不添加检测框标记

## 🔧 环境要求

### 系统要求
- **操作系统**: Linux (推荐 Ubuntu 18.04+) / Windows 10+ / macOS
- **Python版本**: Python 3.8 或更高版本
- **GPU**: NVIDIA GPU (可选，支持CUDA加速)
- **内存**: 最少 4GB RAM，推荐 8GB+

### 硬件建议
- **GPU**: NVIDIA RTX 系列或同等性能GPU (可选)
- **存储**: 至少 10GB 可用空间
- **摄像头**: USB摄像头或网络摄像头 (可选)

## 📦 安装部署

### 第一步：克隆YOLOv5项目
```bash
# 克隆YOLOv5官方仓库
git clone https://github.com/ultralytics/yolov5.git
cd yolov5

# 或者使用您现有的YOLOv5项目目录
```

### 第二步：安装Python依赖
```bash
# 安装PyTorch (根据您的CUDA版本选择)
# CPU版本
pip install torch torchvision torchaudio

# GPU版本 (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# GPU版本 (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install -r requirements.txt

# 额外依赖
pip install opencv-python
pip install pillow
```

### 第三步：准备模型文件
```bash
# 将您的训练好的模型权重文件放置到指定位置
# 默认路径: runs/Jul29_00-30-04_abc0728_0726/weights/last_0728_0726.pt

# 创建目录结构 (如果不存在)
mkdir -p runs/Jul29_00-30-04_abc0728_0726/weights/

# 将模型文件复制到指定位置
cp your_model.pt runs/Jul29_00-30-04_abc0728_0726/weights/last_0728_0726.pt
```

### 第四步：部署检测脚本
```bash
# 将 Pre_cache_realtime.py 复制到YOLOv5项目根目录
cp Pre_cache_realtime.py /path/to/yolov5/

# 确保脚本有执行权限
chmod +x Pre_cache_realtime.py
```

### 第五步：创建输出目录
```bash
# 创建输出目录 (脚本会自动创建，但也可以手动创建)
mkdir -p realtime_output
```

## ⚙️ 配置说明

### 修改配置参数
编辑 `Pre_cache_realtime.py` 文件中的 `main()` 函数：

```python
def main():
    # === 视频源配置 ===
    video_url = 0  # 摄像头索引
    # video_url = "rtsp://user:pass@192.168.1.100:554/stream"  # RTSP流
    # video_url = "path/to/your/video.mp4"  # 视频文件
    
    # === 检测参数配置 ===
    conf_thres = 0.5     # 置信度阈值 (0.1-0.9)
    iou_thres = 0.45     # NMS IoU阈值
    device = ''          # 设备选择: '' 自动, 'cpu' CPU, '0' GPU0
    half = False         # 是否使用半精度推理
    
    # === 保存和显示配置 ===
    show_preview = True  # 是否显示预览窗口
```

### 重要配置项详解

#### 1. 视频源配置 (`video_url`)
```python
# 本地摄像头 (通常从0开始)
video_url = 0

# RTSP网络摄像头
video_url = "rtsp://username:password@192.168.1.100:554/stream1"

# HTTP流
video_url = "http://192.168.1.100:8080/video"

# 本地视频文件
video_url = "/path/to/your/video.mp4"
```

#### 2. 检测参数优化
```python
# 高精度模式 (检测更严格)
conf_thres = 0.7

# 标准模式 (平衡精度和召回率)
conf_thres = 0.5

# 高召回模式 (检测更宽松)
conf_thres = 0.3
```

#### 3. 设备选择策略
```python
device = ''      # 自动选择最佳设备 (推荐)
device = 'cpu'   # 强制使用CPU
device = '0'     # 使用第一块GPU
device = '1'     # 使用第二块GPU
```

## 🚀 运行使用

### 基本运行
```bash
# 进入YOLOv5项目目录
cd /path/to/yolov5

# 运行实时检测
python Pre_cache_realtime.py
```

### 不同场景运行示例

#### 场景1：使用摄像头
```python
# 修改 Pre_cache_realtime.py
video_url = 0  # 默认摄像头
show_preview = True  # 显示预览
```

#### 场景2：处理视频文件
```python
# 修改 Pre_cache_realtime.py
video_url = "input_video.mp4"
show_preview = False  # 后台处理
```

#### 场景3：连接网络摄像头
```python
# 修改 Pre_cache_realtime.py
video_url = "rtsp://admin:123456@192.168.1.100:554/h264"
conf_thres = 0.4  # 适当降低阈值
```

### 运行时操作
- **启动程序**: `python Pre_cache_realtime.py`
- **查看预览**: 如果启用了预览窗口，将显示实时检测结果
- **停止程序**: 按 `Ctrl+C` 或预览窗口中按 `q` 键
- **查看日志**: 终端会显示实时检测状态和统计信息

## 📊 输出说明

### 保存文件格式
```
realtime_output/interval_000_20250803_143025_area_15420_conf_0.85_real.jpg
                └─区间号  └─时间戳     └─面积 └─置信度 └─类别
```

### 文件命名解释
- `interval_000`: 时间区间编号 (第1个3秒区间)
- `20250803_143025`: 检测时间戳 (年月日_时分秒)
- `area_15420`: 检测框面积
- `conf_0.85`: 检测置信度
- `real`: 检测类别 (fake/real)

### 运行日志示例
```
=== YOLOv5 实时车牌检测系统 ===
正在加载YOLOv5模型...
模型加载成功: runs/Jul29_00-30-04_abc0728_0726/weights/last_0728_0726.pt
设备: cuda:0, 类别: ['fake', 'real']
模型加载完成

=== 开始实时检测 ===
视频源: 0
置信度阈值: 0.5
保存模式: 每3秒区间保存最佳检测结果
输出目录: realtime_output
按 'q' 或 Ctrl+C 停止程序
--------------------------------------------------

检测启动时间: 14:30:25
区间 0: 更新最佳检测 -> 面积:15420, 置信度:0.85, 类别:real
区间 0 (第1个3秒) 最佳检测已保存
✓ 已保存: interval_000_20250803_143028_area_15420_conf_0.85_real.jpg

FPS: 15.2 | 当前区间: 2 | 总帧数: 1500 | 检测数: 45 | 已保存: 12
```

## 🔍 故障排除

### 常见问题及解决方案

#### 1. 模型加载失败
**错误**: `FileNotFoundError: 权重文件不存在`
```bash
# 解决方案：检查模型文件路径
ls runs/Jul29_00-30-04_abc0728_0726/weights/last_0728_0726.pt

# 如果文件不存在，修改 Pre_cache_realtime.py 中的 MODEL_PATH
MODEL_PATH = 'path/to/your/model.pt'
```

#### 2. 摄像头无法打开
**错误**: `无法打开视频流`
```python
# 解决方案1：尝试不同的摄像头索引
video_url = 1  # 或 2, 3...

# 解决方案2：使用视频文件替代
video_url = "test_video.mp4"

# 解决方案3：检查摄像头权限
sudo chmod 666 /dev/video0
```

#### 3. CUDA内存不足
**错误**: `CUDA out of memory`
```python
# 解决方案：切换到CPU模式
device = 'cpu'

# 或启用半精度推理
half = True
```

#### 5. 预览窗口无法显示
**错误**: GUI相关错误
```python
# 解决方案：关闭预览模式
show_preview = False

# 或安装GUI支持
sudo apt-get install python3-tk  # Linux
```

### 性能优化建议

## 📝 高级配置

### 自定义模型路径
```python
# 修改 Pre_cache_realtime.py 顶部的常量
MODEL_PATH = 'path/to/your/custom/model.pt'
OUTPUT_DIR = 'custom_output_directory'
```

## 📋 测试验证

### 运行测试脚本
```bash
# 运行环境测试
python test_realtime_detector.py


```

### 预期测试结果
- ✅ 系统环境检查通过
- ✅ 模型文件存在
- ✅ 依赖项完整
- ✅ 模型加载成功
- ✅ 检测功能正常

## 📚 附录

### 支持的视频格式
- **视频文件**: .mp4, .avi, .mov, .mkv, .flv
- **图像序列**: .jpg, .png, .bmp
- **网络流**: RTSP, RTMP, HTTP

### 检测类别
- `fake`: 虚假车牌
- `real`: 真实车牌


def main():
    """
    主函数 - 程序入口点
    配置参数并启动实时检测系统
    """
    print("=== YOLOv5 实时车牌检测系统 ===")
    
    # =====================================================
    # 🎥 视频源配置区域
    # =====================================================
    
    # 选择一种视频源，注释掉其他选项
    
    # 选项1: 本地摄像头 (推荐用于实时监控)
    video_url = 0  # 默认摄像头，尝试 1, 2 如果 0 不工作
    
    # 选项2: RTSP网络摄像头 (推荐用于IP摄像头)
    # video_url = "rtsp://admin:password@192.168.1.100:554/h264/ch1/main/av_stream"
    
    # 选项3: HTTP流 (部分网络摄像头支持)
    # video_url = "http://192.168.1.100:8080/video.cgi"
    
    # 选项4: 本地视频文件 (推荐用于测试和批处理)
    # video_url = "test_video.mp4"
    # video_url = "/home/user/videos/license_plate_video.avi"
    
    # =====================================================
    # 🎯 检测参数配置区域
    # =====================================================
    
    # 置信度阈值 (重要参数)
    conf_thres = 0.5     # 范围: 0.1-0.9
    # 0.3 = 宽松模式 (更多检测结果，可能有误检)
    # 0.5 = 标准模式 (平衡精度和召回率)
    # 0.7 = 严格模式 (更少但更准确的检测结果)
    
    # NMS IoU阈值 (通常不需要修改)
    iou_thres = 0.45     # 去除重复检测框的阈值
    
    # 计算设备选择
    device = ''          # 自动选择最佳设备 (推荐)
    # device = 'cpu'     # 强制使用CPU (兼容性最好)
    # device = '0'       # 使用第一块GPU
    # device = '1'       # 使用第二块GPU
    
    # 半精度推理 (GPU专用，可提升速度)
    half = False         # 推荐设置为 False 确保兼容性
    # half = True        # 启用半精度 (需要GPU支持)
    
    # =====================================================
    # 💾 保存和显示配置区域
    # =====================================================
    
    # 预览窗口设置
    show_preview = True  # 显示实时检测窗口
    # show_preview = False  # 后台运行，不显示窗口 (服务器部署推荐)
    
    # 以下参数保持默认值 (使用固定3秒区间保存策略)
    save_all = False     # 系统内部参数，不要修改
    save_interval = 3.0  # 系统内部参数，不要修改
    
    # =====================================================
    # 🔧 高级配置 (一般用户无需修改)
    # =====================================================
    
    # 如果需要修改模型路径，请编辑文件顶部的 MODEL_PATH 常量
    # 如果需要修改输出目录，请编辑文件顶部的 OUTPUT_DIR 常量
    
    # =====================================================
    # 🚀 启动检测器
    # =====================================================
    
    try:
        # 创建实时检测器实例
        detector = RealtimeDetector(
            video_url=video_url,        # 视频源
            conf_thres=conf_thres,      # 置信度阈值
            iou_thres=iou_thres,        # IoU阈值
            device=device,              # 计算设备
            half=half                   # 是否使用半精度
        )
        
        # 启动实时检测
        detector.run_realtime(
            save_all=save_all,          # 保存策略
            save_interval=save_interval, # 保存间隔
            show_preview=show_preview   # 是否显示预览
        )
        
    except Exception as e:
        print(f"初始化失败: {e}")
        import traceback
        traceback.print_exc()


# =====================================================
# 📋 配置模板说明
# =====================================================

"""
常用配置模板:

1. 办公室监控模式:
   video_url = 0
   conf_thres = 0.6
   show_preview = True
   device = ''

2. 服务器批处理模式:
   video_url = "input_video.mp4"
   conf_thres = 0.5
   show_preview = False
   device = 'cpu'

3. 高性能GPU模式:
   video_url = 0
   conf_thres = 0.5
   device = '0'
   half = True

4. 网络摄像头模式:
   video_url = "rtsp://admin:123456@192.168.1.100:554/stream"
   conf_thres = 0.4
   show_preview = True
   device = ''

5. 测试验证模式:
   video_url = "test_video.mp4"
   conf_thres = 0.3
   show_preview = True
   device = 'cpu'
"""