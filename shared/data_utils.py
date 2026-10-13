"""共享数据工具函数"""
from pathlib import Path
from typing import Dict, List, Optional


def validate_image_path(path: str) -> bool:
    """验证图像路径是否存在"""
    return Path(path).exists()


def get_image_files(directory: str, extensions: tuple = (".png", ".jpg", ".jpeg", ".tif", ".tiff")) -> List[str]:
    """获取目录下所有图像文件"""
    p = Path(directory)
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return sorted([str(f) for f in p.iterdir() if f.suffix.lower() in extensions])
