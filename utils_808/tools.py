# 导入计算机视觉库，用于图像和视频处理
import cv2
import os
# 导入PyTorch深度学习框架
import torch
# 导入垃圾回收模块，用于主动清理内存
import gc
import time

# 尝试导入 pygame, 若未安装则保持功能降级
try:
    import pygame  # type: ignore
    _HAS_PYGAME = True
except Exception as _e:
    pygame = None  # 占位
    _HAS_PYGAME = False
    print(f"[提示] 未能导入 pygame ({_e})，将跳过音频播放功能。运行 'python -m pip install pygame' 安装后可启用声音。")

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
        
        # print(f"GPU内存状态: 分配={allocated:.1f}MB, 保留={reserved:.1f}MB, 使用率={usage_percent:.1f}%")
        
        # 如果内存使用率过高，输出警告并执行额外的清理操作
        if usage_percent > 90:
            print(f"⚠️ 警告: 内存使用率高达 {usage_percent:.1f}%，可能导致内存溢出!")
            # 再次触发垃圾收集
            gc.collect(0)
            gc.collect(1)
            gc.collect(2)
            torch.cuda.empty_cache()

_pygame_inited = False

def play_mp3(mp3_path: str):
    """播放 mp3，若 pygame 不存在或初始化失败则安全跳过。"""
    global _pygame_inited
    if not _HAS_PYGAME:
        return  # 已在导入阶段提示
    try:
        if not _pygame_inited:
            pygame.mixer.init()
            _pygame_inited = True
        if not os.path.exists(mp3_path):
            print(f"[音频] 文件不存在: {mp3_path}")
            return
        start = time.time()
        pygame.mixer.music.load(mp3_path)
        pygame.mixer.music.play()
        print(f"[音频] 播放 {mp3_path} ...")
        # 给一点时间启动播放线程
        time.sleep(0.1)
    except Exception as e:
        print(f"[音频] 播放失败: {e}")
    finally:
        try:
            if pygame and pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass
        stop = time.time()
        print(start, stop)
        print("[音频] 结束。")
