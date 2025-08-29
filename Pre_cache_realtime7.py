# 导入操作系统接口模块，用于文件路径操作
import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'  # 或者 'wayland'
# 导入系统特定的参数和函数
import sys
# 导入路径操作库，提供面向对象的路径接口
from pathlib import Path

# 获取当前脚本文件的绝对路径
FILE = Path(__file__).absolute()
# 将当前脚本所在目录添加到Python搜索路径中，以便导入项目内的模块
sys.path.append(FILE.parents[0].as_posix())

# 从utils_808.front导入实时检测器类
from utils_808.front import RealtimeDetector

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
