"""
将原始 query 分解为 subquery
"""
import json

from src.llm_clients import doubao_client

llm = doubao_client.DoubaoClient()


def bioasq_decompose_query():
    """
    分解 query 为 subquery 列表
    """
    query_file = "./data/dataset/bioasq/training11b.json"
    min_id = 504
    max_id = 1130

    # 读取 BioASQ 查询数据
    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)
    query_data = query_data["questions"]
    query_data = [query for query in query_data if query["type"] == "summary"]
    print("len(query_data):", len(query_data))

    # 读取已有的结果文件
    subquery_file = "./experiments/bioasq/jsons/subqueries.json"
    with open(subquery_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    for query_id, query in enumerate(query_data, 1):
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query:", query_id)
        subqueries = llm.decompose_query(query["body"])["subqueries"]

        results.append({
            "id": query_id,
            "query": query["body"],
            "ideal_answer": query["ideal_answer"],
            "subqueries": subqueries,
        })

        with open(subquery_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def medquad_decompose_query():
    """
    分解 MedQuad query 为 subquery 列表
    """
    query_file = "./experiments/medquad/jsons/mplus_health_topics_qa.json"
    min_id = 1
    max_id = 200

    # 读取 MedQuad 查询数据
    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)
    print("len(query_data):", len(query_data))

    subquery_file = "./experiments/medquad/jsons/doubao_subqueries.json"
    results = []
    # # 读取已有的结果文件
    # subquery_file = "./experiments/bioasq/jsons/subqueries.json"
    # with open(subquery_file, "r", encoding="utf-8") as f:
    #     results = json.load(f)

    for item in query_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query:", query_id)
        subqueries = llm.decompose_query(item["query"])["subqueries"]

        results.append({
            "id": query_id,
            "query": item["query"],
            "ans": item["ans"],
            "subqueries": subqueries,
        })

        with open(subquery_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def bnpb_decompose_query():
    """
    分解 BNPB query 为 subquery 列表
    """
    query_file = "./experiments/bnpb/jsons/filtered_questions.json"
    min_id = 47
    max_id = 149

    # 读取查询数据
    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)
    print("len(query_data):", len(query_data))

    subquery_file = "./experiments/bnpb/jsons/doubao_subqueries.json"
    # 读取已有的结果文件
    with open(subquery_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    for query_id, query in enumerate(query_data, 1):
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query:", query_id)
        subqueries = llm.decompose_query(query)["subqueries"]

        results.append({
            "id": query_id,
            "query": query,
            "subqueries": subqueries,
        })

        with open(subquery_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def main():
    """
    主函数
    """
    # bioasq_decompose_query()
    # medquad_decompose_query()
    bnpb_decompose_query()


if __name__ == "__main__":
    main()
