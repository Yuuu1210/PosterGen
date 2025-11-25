"""
提取 query 中的 biomedical entity
"""
import json
import os

from src.llm_clients import doubao_client

llm = doubao_client.DoubaoClient()


def extract_query_entities():
    """
    处理数据集中的 query, 提取出 query 中的 biomedical entity
    """
    dataset = "bnpb"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    entities_file = f"./experiments/{dataset}/jsons/doubao_subquery_entities.json"
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)
    # with open(entities_file, "r", encoding="utf-8") as f:
    #     results = json.load(f)
    results = []

    for item in query_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print(f"processing query {query_id}")
        # subqueries 是一个 dict, 键包含 introduction, mechanism, application, challenges
        subqueries = item["subqueries"]

        # 提取 query 中的 biomedical entity
        intro_entities = llm.extract_biomedical_entities(
            subqueries["introduction"])["entities"]
        mech_entities = llm.extract_biomedical_entities(
            subqueries["mechanism"])["entities"]
        appl_entities = llm.extract_biomedical_entities(
            subqueries["application"])["entities"]
        chal_entities = llm.extract_biomedical_entities(
            subqueries["challenges"])["entities"]

        results.append({
            "id": query_id,
            "query": item["query"],
            # # "ideal_answer": item["ideal_answer"],
            # "ans": item["ans"],
            "subqueries": subqueries,
            "entities": {
                "introduction": intro_entities,
                "mechanism": mech_entities,
                "application": appl_entities,
                "challenges": chal_entities
            }
        })

        with open(entities_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def ad_extract_query_entities():
    """
    进行 answer-driven 的 entity 提取
    """
    dataset = "bnpb_ad"
    # query_file = "./data/dataset/bioasq/training11b.json"
    # query_file = "./experiments/medquad/jsons/mplus_health_topics_qa.json"
    query_file = "./experiments/bnpb/jsons/filtered_questions.json"
    entities_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
    min_id = 1
    max_id = 149

    # # 读取 BioASQ 查询数据
    # with open(query_file, "r", encoding="utf-8") as f:
    #     query_data = json.load(f)
    # query_data = query_data["questions"]
    # query_data = [query for query in query_data if query["type"] == "summary"]
    # print("len(query_data):", len(query_data))

    # 读取 MedQuad 查询数据
    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)
    print("len(query_data):", len(query_data))

    if not os.path.exists(entities_file):
        results = []
    else:
        with open(entities_file, "r", encoding="utf-8") as f:
            results = json.load(f)

    for query_id, query in enumerate(query_data, 1):
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query:", query_id)
        entities = llm.extract_biomedical_entities(query)["entities"]

        results.append({
            "id": query_id,
            "query": query,
            # "ideal_answer": query["ideal_answer"],
            "entities": entities,
        })

        with open(entities_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def main():
    """
    主函数
    """
    # extract_query_entities()
    ad_extract_query_entities()


if __name__ == "__main__":
    main()
