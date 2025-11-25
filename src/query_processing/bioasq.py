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
    normalized_entity_file = "./experiments/bioasq/jsons/doubao_subquery_entities_normalized.json"
    query_file = "./experiments/bioasq/jsons/doubao_rewritten_query.json"

    with open(normalized_entity_file, "r", encoding="utf-8") as f:
        normalized_entity_data = json.load(f)

    if os.path.exists(query_file):
        with open(query_file, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = []

    min_id = 888
    max_id = 1130
    for item in normalized_entity_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        logger.info("-" * 50)
        query = item["query"]

        # 对 introduction, mechanism, application, challenge 重写 query
        aspects = ["introduction", "mechanism", "application", "challenge"]
        pubmed_queries = {}
        serper_queries = {}
        for aspect in aspects:
            logger.info("processing query %d %s", query_id, aspect)
            pubmed_query = llm.rewrite_pubmed_query(
                query, aspect, item[f"{aspect}_entity_to_mesh"])["pubmed_query"]
            serper_query = llm.rewrite_serper_query(
                query, aspect,
                list(item[f"{aspect}_entity_to_mesh"].keys()))["serper_query"]
            pubmed_queries[aspect] = pubmed_query
            serper_queries[aspect] = serper_query

        result.append({
            "id": query_id,
            "query": query,
            "ideal_answer": item["ideal_answer"],
            "pubmed_queries": pubmed_queries,
            "serper_queries": serper_queries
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
