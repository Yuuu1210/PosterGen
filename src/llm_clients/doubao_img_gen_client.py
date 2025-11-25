"""
与豆包图像生成模型交互
"""
import io
import json
import os

import requests
from PIL import Image
from volcenginesdkarkruntime import Ark

import settings
from src.utils import logger_config

logger = logger_config.get_logger(__name__)


class DoubaoImgGenClient:
    """
    豆包图像生成模型客户端
    """

    def __init__(self):
        self.client = Ark(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key=settings.ARK_API_KEY,
        )

    def generate_image(self, prompt: str, output_file: str) -> str:
        """
        根据提示生成图像
        prompt: 图像生成的文本提示
        output_file: 输出文件路径
        """
        prompt += f""

        img_response = self.client.images.generate(
            model=settings.ARK_IMGGEN_ENDPOINT_ID,
            prompt=prompt,
            # 786*1024 接近 A4 竖版
            size="768*1088",
            guidance_scale=7.5,
            seed=12345,
            watermark=False)

        img_url = img_response.data[0].url

        # 1. 从URL下载图片
        print("正在下载图片...")
        response = requests.get(img_url)
        # 检查请求是否成功
        response.raise_for_status()

        # 2. 使用Pillow打开图片数据
        # response.content是图片的二进制数据
        # io.BytesIO将其转换为一个内存中的二进制流，使Pillow可以像读取文件一样读取它
        image_bytes = io.BytesIO(response.content)
        img = Image.open(image_bytes)

        # 3. 将图片保存为PDF
        # 为了确保能顺利保存为PDF，最好将图片转换为RGB模式
        # 因为某些图片格式（如PNG）可能包含Alpha透明通道，直接保存为PDF时可能出错
        if img.mode == 'RGBA' or img.mode == 'P':
            img = img.convert('RGB')

        # 保存为PDF
        img.save(output_file, "PDF", resolution=100.0)


def main():
    """
    主函数
    """
    pass


if __name__ == "__main__":
    main()
