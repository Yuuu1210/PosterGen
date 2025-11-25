"""
实现 叙事性 metric
"""
import json
import os

from src.llm_clients import doubao_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()

logger = logger_config.get_logger(__name__)


def evaluate_narrative_score():
    """
    评估叙事性分数
    """
    dataset = "bioasq"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    result_file = f"./experiments/{dataset}/results/narrative_scores.json"
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    if not os.path.exists(result_file):
        score_data = []
        overall_scores = [0, 0, 0]
    else:
        with open(result_file, "r", encoding="utf-8") as f:
            score_data = json.load(f)
        overall_scores = score_data[-1]["overall_scores"]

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
            section_content_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/section_content.json"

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

        narrative_score = llm.evaluate_narrative_score(
            query, poster_text)["narrative_score"]
        # 将列表中的每个元素从字符串转换为整数
        try:
            narrative_score = [int(score) for score in narrative_score]
        except ValueError:
            print(
                f"Error: Could not convert scores to integers for query_id {query_id}. Received: {narrative_score}"
            )
            continue  # 跳过这个有问题的条目

        overall_scores = [
            x + y for x, y in zip(overall_scores, narrative_score)
        ]
        avg_score = [x / query_id for x in overall_scores]
        for score in avg_score:
            print(f"{score:.4f}", end=" ")
        print("\n")

        score_data.append({
            "id": query_id,
            "query": query,
            "narrative_score": narrative_score,
            "overall_scores": overall_scores
        })
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(score_data, f, indent=4, ensure_ascii=False)


def ad_evaluate_narrative_score():
    """
    评估叙事性分数
    """
    dataset = "bnpb_ad"
    query_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
    result_file = f"./experiments/{dataset}/results/narrative_scores.json"
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    if not os.path.exists(result_file):
        score_data = []
        overall_scores = [0, 0, 0]
    else:
        with open(result_file, "r", encoding="utf-8") as f:
            score_data = json.load(f)
        overall_scores = score_data[-1]["overall_scores"]

    for item in query_data:
        query_id = item["id"]
        query = item["query"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query id:", query_id)
        poster_text = ""
        section_content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content.json"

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

        narrative_score = llm.evaluate_narrative_score(
            query, poster_text)["narrative_score"]
        # 将列表中的每个元素从字符串转换为整数
        try:
            narrative_score = [int(score) for score in narrative_score]
        except ValueError:
            print(
                f"Error: Could not convert scores to integers for query_id {query_id}. Received: {narrative_score}"
            )
            continue  # 跳过这个有问题的条目

        overall_scores = [
            x + y for x, y in zip(overall_scores, narrative_score)
        ]
        avg_score = [x / query_id for x in overall_scores]
        for score in avg_score:
            print(f"{score:.4f}", end=" ")
        print("\n")

        score_data.append({
            "id": query_id,
            "query": query,
            "narrative_score": narrative_score,
            "overall_scores": overall_scores
        })
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(score_data, f, indent=4, ensure_ascii=False)


def llm_evaluate_narrative_score():
    """
    评估叙事性分数
    """
    dataset = "bioasq"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    result_file = f"./experiments/{dataset}/results/narrative_scores_llm.json"
    min_id = 1
    max_id = 1130

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    if not os.path.exists(result_file):
        score_data = []
        overall_scores = [0, 0, 0]
    else:
        with open(result_file, "r", encoding="utf-8") as f:
            score_data = json.load(f)
        overall_scores = score_data[-1]["overall_scores"]

    for item in query_data:
        query_id = item["id"]
        query = item["query"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print("processing query id:", query_id)
        poster_text = ""
        content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content_llm.json"

        if not os.path.exists(content_file):
            continue
        with open(content_file, "r", encoding="utf-8") as f:
            section_data = json.load(f)

        # section_data 是一个 dict, 键为 introduction, mechanism, application, challenges
        for aspect, section_text in section_data.items():
            poster_text += f"{aspect.capitalize()}:\n{section_text}\n"

        narrative_score = llm.evaluate_narrative_score(
            query, poster_text)["narrative_score"]
        # 将列表中的每个元素从字符串转换为整数
        try:
            narrative_score = [int(score) for score in narrative_score]
        except ValueError:
            print(
                f"Error: Could not convert scores to integers for query_id {query_id}. Received: {narrative_score}"
            )
            continue  # 跳过这个有问题的条目

        overall_scores = [
            x + y for x, y in zip(overall_scores, narrative_score)
        ]
        avg_score = [x / query_id for x in overall_scores]
        for score in avg_score:
            print(f"{score:.4f}", end=" ")
        print("\n")

        score_data.append({
            "id": query_id,
            "query": query,
            "narrative_score": narrative_score,
            "overall_scores": overall_scores
        })
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(score_data, f, indent=4, ensure_ascii=False)


def main():
    """
    主函数
    """
    # evaluate_narrative_score()
    # ad_evaluate_narrative_score()
    llm_evaluate_narrative_score()


if __name__ == "__main__":
    main()
