import os

# 基础路径：web 文件夹的父目录（项目根目录）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 模型权重路径
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "weight", "yolo_best.pt")
#LPRNET_MODEL_PATH = os.path.join(BASE_DIR, "weight", "0.965_LPRNet__iteration_30000.pth")
#LPRNET_MODEL_PATH = os.path.join(BASE_DIR, "weight", "0.92_balance_LPRNet__iteration_56000.pth")
LPRNET_MODEL_PATH = os.path.join(BASE_DIR, "weight", "0.92_CBLPRD_LPRNet__iteration_40000.pth")
# 车牌字符集（与训练时保持一致）
CHARS = [
    '京', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑',
    '苏', '浙', '皖', '闽', '赣', '鲁', '豫', '鄂', '湘', '粤',
    '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁',
    '新',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M',
    'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'I', 'O', ''
]

# 设备配置
DEVICE = "cpu"  # 改为 "cuda:0" 可使用 GPU

# LPRNet 参数
LPR_MAX_LEN = 8
CLASS_NUM = len(CHARS)
DROPOUT_RATE = 0.0

# 上传文件配置
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

# ========== 车牌裁剪 Padding 配置 ==========
# Padding模式: 'ratio' (按比例) 或 'fixed' (固定像素)
CROP_PAD_MODE = 'ratio'      # 可选: 'ratio' 或 'fixed'
CROP_PAD_VALUE_X = 0.1       # 左右 padding: 0.1 表示各边扩展10%的bbox宽度
CROP_PAD_VALUE_Y = 0.15      # 上下 padding: 0.15 表示各边扩展15%的bbox高度
                             # ratio模式: 比例值(0-1)
                             # fixed模式: 像素值
# ==========================================

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
