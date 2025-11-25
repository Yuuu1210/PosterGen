"""
统计 pdf 相关信息
"""
import json
import os
import re
from pathlib import Path

import fitz


def is_pdf_valid(pdf_path: str) -> bool:
    """
    判断 pdf 是否有效
    """
    doc = None
    try:
        # 使用 'with' 语句确保文件资源被正确关闭
        with fitz.open(pdf_path) as doc:
            # 1. 基本打开检查：如果 'with' 语句成功执行，表示文件至少可以被识别和打开。

            # 2. 页面数量检查：获取页面数。如果失败，可能意味着内部结构问题。
            num_pages = doc.page_count
            # print(f"'{pdf_path}' 成功打开，包含 {num_pages} 页。")

            if num_pages == 0:
                print(f"'{pdf_path}' 包含 0 页。pdf 损坏")
                return False

        return True

    except Exception as e:
        # 捕获其他可能的异常（如内存错误、权限问题等）
        print(f"处理 '{pdf_path}' 时发生意外错误: {e}")
        return False


def is_pubmed_pdf(pdf_path: str):
    """
    根据 pdf 文件名判断 pdf 是否来自 pubmed
    """
    pdf_name = Path(pdf_path).name
    pattern = r"^PMID\d{8}\.pdf$"
    match = re.fullmatch(pattern, pdf_name, re.IGNORECASE)
    return bool(match)


def count_valid_pdfs():
    """
    统计 pdf 来源以及是否损坏
    """
    min_id = 1
    max_id = 1130

    damaged_pubmed_pdfs = []
    valid_pubmed_pdfs = []
    damaged_ddg_pdfs = []
    valid_ddg_pdfs = []

    for query_id in range(min_id, max_id + 1):
        pdf_dir = Path(f"./experiments/bioasq_ad/docs/{query_id}/")

        if not pdf_dir.is_dir():
            print(f"{pdf_dir} does not exists or is not a directory")
            continue

        all_pdfs = list(pdf_dir.rglob('*.pdf'))

        for full_path in all_pdfs:
            # 过滤掉 Jupyter Notebook 的检查点文件
            if ".ipynb_checkpoints" in str(full_path):
                continue

            # 1. 只调用一次函数，将结果存入变量
            pdf_is_valid = is_pdf_valid(str(full_path))  # 确保传入的是字符串
            pdf_is_pubmed = is_pubmed_pdf(str(full_path))

            # 2. 使用变量进行逻辑判断
            if pdf_is_valid and pdf_is_pubmed:
                valid_pubmed_pdfs.append(full_path)
            elif not pdf_is_valid and pdf_is_pubmed:
                damaged_pubmed_pdfs.append(full_path)
            elif pdf_is_valid and not pdf_is_pubmed:
                valid_ddg_pdfs.append(full_path)
            elif not pdf_is_valid and not pdf_is_pubmed:
                damaged_ddg_pdfs.append(full_path)

    print("valid_pubmed_pdfs:", len(valid_pubmed_pdfs))
    print("damaged_pubmed_pdfs:", len(damaged_pubmed_pdfs))
    print("valid_ddg_pdfs:", len(valid_ddg_pdfs))
    print("damaged_ddg_pdfs:", len(damaged_ddg_pdfs))


def count_pdfs_by_aspect():
    """
    统计不同 aspect 子目录下的 PDF 文件数量。
    """
    min_id = 1
    max_id = 1130
    aspect_counts = {
        'introduction': 0,
        'mechanism': 0,
        'application': 0,
        'challenge': 0
    }

    for query_id in range(min_id, max_id + 1):
        pdf_dir = Path(f"./experiments/bioasq/docs/{query_id}/")

        if not pdf_dir.is_dir():
            print(f"错误: 目录 '{pdf_dir}' 不存在或不是一个目录。")
            continue

        for pdf_path in pdf_dir.rglob('*.pdf'):
            pdf_is_valid = is_pdf_valid(str(pdf_path))

            if not pdf_is_valid:
                continue

            # 获取每个 PDF 文件的父目录名称 (这就是我们的 "aspect")
            parent_folder_name = pdf_path.parent.name

            # 6. 如果父目录名在我们关心的 aspect 列表中，则增加对应计数
            if parent_folder_name in aspect_counts:
                aspect_counts[parent_folder_name] += 1

    print(aspect_counts)


def main():
    """
    主程序入口
    """
    count_valid_pdfs()
    # count_pdfs_by_aspect()


if __name__ == "__main__":
    main()
