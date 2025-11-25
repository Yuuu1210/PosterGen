"""
构建 bnpb 数据集
"""
import json
import os

from src.llm_clients import doubao_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()
logger = logger_config.get_logger(__name__)


def construct_bnpb():
    """
    构建 bnpb 数据集
    """
    themes_file = "./experiments/bnpb/jsons/themes.json"
    questions_file = "./experiments/bnpb/jsons/questions.json"
    filtered_questions_file = "./experiments/bnpb/jsons/filtered_questions.json"

    if not os.path.exists(themes_file):
        # 为每个预定义的类别生成主题
        themes = llm.generate_themes_for_category()["themes"]

        with open(themes_file, "w", encoding="utf-8") as f:
            json.dump(themes, f, ensure_ascii=False, indent=4)
    else:
        with open(themes_file, "r", encoding="utf-8") as f:
            themes = json.load(f)

    questions = {}
    if not os.path.exists(questions_file):
        # 为每个主题生成探索性问题
        for category, ts in themes.items():
            for theme in ts:
                questions[theme] = llm.generate_questions_for_theme(
                    theme["questions"])

        with open(questions_file, "w", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=4)
    else:
        with open(questions_file, "r", encoding="utf-8") as f:
            questions = json.load(f)

    filtered_questions = []
    # 筛选问题
    for theme, qs in questions.items():
        for question in qs:
            if llm.validate_questions(question)["valid"]:
                filtered_questions.append(question)
    with open(filtered_questions_file, "w", encoding="utf-8") as f:
        json.dump(filtered_questions, f, ensure_ascii=False, indent=4)


def main():
    """
    主程序入口
    """
    construct_bnpb()


if __name__ == "__main__":
    main()
