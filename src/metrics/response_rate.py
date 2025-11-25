"""
评估 poster 中的文本对原始问题的回答率
"""
import json
import os

from src.llm_clients import doubao_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()

logger = logger_config.get_logger(__name__)


def bioasq_evaluate_response_rate():
    """
    评估回答率
    """
    query_file = "./experiments/bioasq/jsons/doubao_subqueries.json"
    min_id = 1
    max_id = 1130

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    count = 0
    for item in query_data:
        query_id = item["id"]
        query = item["query"]
        subqueries = item["subqueries"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query id:", query_id)
        poster_text = ""
        for aspect, subquery in subqueries.items():
            section_content_file = f"./experiments/bioasq/retrieval/{query_id}/{aspect}/section_content.json"

            if not os.path.exists(section_content_file):
                continue
            with open(section_content_file, "r", encoding="utf-8") as f:
                section_data = json.load(f)

            points_text = ""
            for point in section_data.get("bullet_points", []):
                points_text += point + " "

            poster_text += section_data.get("title", "") + "\n"
            poster_text += section_data.get("summary", "") + "\n"
            poster_text += points_text + "\n"

        if llm.is_query_answered(query, poster_text)["is_answered"]:
            count += 1

    print(f"Response Rate: {count / (max_id - min_id + 1):.4f}")


def bioasq_ad_evaluate_response_rate():
    """
    评估回答率
    """
    query_file = "./experiments/bioasq_ad/jsons/doubao_query_entities.json"
    min_id = 1
    max_id = 1130

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    count = 0
    for item in query_data:
        query_id = item["id"]
        query = item["query"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query id:", query_id)
        poster_text = ""
        section_content_file = f"./experiments/bioasq_ad/retrieval/{query_id}/section_content.json"

        if os.path.exists(section_content_file):
            with open(section_content_file, "r", encoding="utf-8") as f:
                section_data = json.load(f)

            points_text = ""
            for point in section_data.get("bullet_points", []):
                points_text += point + " "

            poster_text += section_data.get("title", "") + "\n"
            poster_text += section_data.get("summary", "") + "\n"
            poster_text += points_text + "\n"

        if llm.is_query_answered(query, poster_text)["is_answered"]:
            count += 1

    print(f"Response Rate: {count / (max_id - min_id + 1):.4f}")


def main():
    """
    主函数
    """
    # bioasq_evaluate_response_rate()
    bioasq_ad_evaluate_response_rate()


if __name__ == "__main__":
    main()
