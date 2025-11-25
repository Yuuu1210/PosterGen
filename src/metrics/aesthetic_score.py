"""
评估美学评分
"""
import json
import os

from src.llm_clients import doubao_client, doubao_vis_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()
llm_vis = doubao_vis_client.DoubaoVisClient()

logger = logger_config.get_logger(__name__)


def evaluate_aesthetic_score():
    """
    评估美学分数
    """
    example_ids = [
        38, 87, 89, 109, 132, 149, 154, 159, 177, 282, 288, 332, 519, 530, 535,
        567, 584, 586, 597, 598, 612, 706, 721, 736, 739, 741, 762, 770, 798,
        826, 828, 830, 837, 843, 888, 912, 918, 957, 964, 972, 975, 988, 1027,
        1049, 1059, 1077, 1091, 1103, 1112, 1128
    ]

    count = 0
    for eid in example_ids:
        dataset = "bioasq"
        query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
        result_file = f"./experiments/{dataset}/results/aesthetic_scores.json"
        min_id = eid
        max_id = eid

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
            count += 1
            poster_pdf = f"./experiments/{dataset}/output_pdfs/{query_id}.pdf"

            if not os.path.exists(poster_pdf):
                continue

            aesthetic_score = llm_vis.evaluate_aesthetic_score(
                poster_pdf)["aesthetic_score"]
            # 将列表中的每个元素从字符串转换为整数
            try:
                aesthetic_score = [int(score) for score in aesthetic_score]
            except ValueError:
                print(
                    f"Error: Could not convert scores to integers for query_id {query_id}. Received: {aesthetic_score}"
                )
                continue  # 跳过这个有问题的条目

            overall_scores = [
                x + y for x, y in zip(overall_scores, aesthetic_score)
            ]
            avg_score = [x / count for x in overall_scores]
            print("avg score:", end=" ")
            for score in avg_score:
                print(f"{score:.4f}", end=" ")
            print("\n")

            score_data.append({
                "id": query_id,
                "query": query,
                "aesthetic_score": aesthetic_score,
                "overall_scores": overall_scores
            })
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(score_data, f, indent=4, ensure_ascii=False)


def main():
    """
    主函数
    """
    evaluate_aesthetic_score()


if __name__ == "__main__":
    main()
