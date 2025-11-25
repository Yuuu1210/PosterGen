"""
重写 user query
"""
import json
import os

from src.llm_clients import doubao_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()

logger = logger_config.get_logger(__name__)


def build_pubmed_serper_queries():
    """
    重写 user query 为 pubmed query 和 serper query
    """
    normalized_entity_file = "./experiments/bioasq_ad/jsons/doubao_query_entities_normalized.json"
    query_file = "./experiments/bioasq_ad/jsons/doubao_rewritten_query.json"

    with open(normalized_entity_file, "r", encoding="utf-8") as f:
        normalized_entity_data = json.load(f)

    if os.path.exists(query_file):
        with open(query_file, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = []

    min_id = 1
    max_id = 1130
    for item in normalized_entity_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        logger.info("-" * 50)
        query = item["query"]

        # 直接重写 query
        logger.info("processing query %d", query_id)
        pubmed_query = llm.ad_rewrite_pubmed_query(
            query, item["entity_to_mesh"])["pubmed_query"]
        serper_query = llm.ad_rewrite_serper_query(
            query, list(item["entity_to_mesh"].keys()))["serper_query"]

        # 这里的键使用 pubmed_queries 和 serper_queries 方便与之前的代码兼容
        result.append({
            "id": query_id,
            "query": query,
            "ideal_answer": item["ideal_answer"],
            "pubmed_queries": pubmed_query,
            "serper_queries": serper_query
        })

        with open(query_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)


def main():
    """
    主函数
    """
    build_pubmed_serper_queries()


if __name__ == "__main__":
    main()
