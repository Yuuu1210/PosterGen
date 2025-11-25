"""
为数据集中的 query 选择 en textbooks
"""
import json
import os

from src.llm_clients import doubao_client
from src.utils import logger_config

logger = logger_config.get_logger(__name__)

llm = doubao_client.DoubaoClient()


def select_en_textbooks():
    """
    选择 en 教科书
    """
    dataset = "bnpb"
    dataset_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    textbook_file = f"./experiments/{dataset}/jsons/doubao_en_textbooks.json"

    with open(dataset_file, "r", encoding="utf-8") as f:
        dataset_data = json.load(f)

    if os.path.exists(textbook_file):
        with open(textbook_file, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = []

    # 限制 query_id 在 [min_id, max_id] 之间
    min_id = 1
    max_id = 149
    for item in dataset_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        logger.info("processing query %d", query_id)
        subqueries = item["subqueries"]
        textbooks = {}
        for aspect, subquery in subqueries.items():
            response = llm.select_en_textbooks(aspect, subquery)["textbook"]
            textbooks[aspect] = response

        result.append({
            "id": query_id,
            "query": item["query"],
            # "ideal_answer": item["ideal_answer"],
            "subqueries": subqueries,
            "textbooks": textbooks,
        })

        with open(textbook_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)


def ad_select_en_textbooks():
    """
    为 ad 选择 en 教科书
    """
    dataset = "bnpb_ad"
    dataset_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
    textbook_file = f"./experiments/{dataset}/jsons/doubao_en_textbooks.json"

    with open(dataset_file, "r", encoding="utf-8") as f:
        dataset_data = json.load(f)

    if os.path.exists(textbook_file):
        with open(textbook_file, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = []

    # 限制 query_id 在 [min_id, max_id] 之间
    min_id = 1
    max_id = 149
    for item in dataset_data:
        query_id = item["id"]
        query = item["query"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        logger.info("processing query %d", query_id)
        textbooks = llm.ad_select_en_textbooks(query)["textbook"]

        result.append({
            "id": query_id,
            "query": query,
            # "ans": item["ans"],
            "textbooks": textbooks,
        })

        with open(textbook_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)


def main():
    """
    主程序入口
    """
    # select_en_textbooks()
    ad_select_en_textbooks()


if __name__ == "__main__":
    main()
