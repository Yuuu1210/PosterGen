"""
使用 MinerU 解析 pdf
启用 autodl vpn 速度更快, 可能由于模型需要翻墙

-----------------------------------------------------
AutoDL vpn: source /etc/network_turbo
取消加速: unset http_proxy && unset https_proxy
终端重新加载配置: source ~/.bashrc
清理回收站: rm -rf 文件夹/.Trash-0
-----------------------------------------------------
"""
from pathlib import Path

from src.data_ingestion import mineru_demo
from src.utils import logger_config

logger = logger_config.get_logger(__name__)


def pdf_to_markdown():
    """
    将 pdf_dir 目录下的所有 pdf 调用 magic-pdf 转为 markdown。
    """
    min_id = 1
    max_id = 149
    dataset = "bnpb"

    for query_id in range(min_id, max_id + 1):
        pdf_dir = Path(f"./experiments/{dataset}/docs/{query_id}/")

        if not pdf_dir.is_dir():
            print(f"{pdf_dir} does not exists or is not a directory")
            continue

        logger.info("processing query %d", query_id)
        all_pdfs = list(pdf_dir.rglob('*.pdf'))

        for full_path in all_pdfs:
            # MinerU 处理 pdf
            try:
                mineru_demo.parse_doc([full_path],
                                      full_path.parent,
                                      backend="pipeline")
                logger.info("pdf %s processed", full_path.name)
            except Exception as e:
                logger.error("Error processing %s", full_path)


def main():
    """
    主程序入口
    """
    pdf_to_markdown()


if __name__ == "__main__":
    main()
