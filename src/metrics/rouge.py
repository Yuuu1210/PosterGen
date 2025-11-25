"""
负责完成 ROUGE 评测指标的计算
"""
import json
import os

from rouge_score import rouge_scorer
from tqdm import tqdm  # 引入 tqdm 来显示进度条，处理大量数据时很方便


def calculate_average_rouge_scores(candidates: list, references: list):
    """
    为一一对应的候选句和参考句列表计算平均 ROUGE 分数。

    参数:
        candidates (list): 模型生成的句子列表。
        references (list): 参考句子列表。

    返回:
        dict: 一个字典，包含 'rouge1', 'rouge2', 'rougeL' 的平均分数。
            每个分数都是一个包含 'precision', 'recall', 和 'fmeasure' 的字典。
    """
    if len(candidates) != len(references):
        raise ValueError("候选句和参考句的数量必须相同。")

    # 1. 只在循环外初始化一次 scorer
    rouge_types = ['rouge1', 'rouge2', 'rougeL']
    scorer = rouge_scorer.RougeScorer(rouge_types,
                                      use_stemmer=True,
                                      split_summaries=True)

    # 2. 初始化用于累加分数的变量
    total_scores = {
        'rouge1': {
            'p': 0,
            'r': 0,
            'f': 0
        },
        'rouge2': {
            'p': 0,
            'r': 0,
            'f': 0
        },
        'rougeL': {
            'p': 0,
            'r': 0,
            'f': 0
        },
    }

    num_pairs = len(candidates)

    # 3. 循环处理每一对句子
    # 使用 tqdm 可以为您的 100 个句子循环提供一个漂亮的进度条
    for candidate, reference in tqdm(zip(candidates, references),
                                     total=num_pairs,
                                     desc="Calculating ROUGE"):
        scores = scorer.score(reference, candidate)
        for rouge_type in rouge_types:
            total_scores[rouge_type]['p'] += scores[rouge_type].precision
            total_scores[rouge_type]['r'] += scores[rouge_type].recall
            total_scores[rouge_type]['f'] += scores[rouge_type].fmeasure

    # 4. 计算平均分
    average_scores = {
        'rouge1': {},
        'rouge2': {},
        'rougeL': {},
    }

    for rouge_type in rouge_types:
        average_scores[rouge_type][
            'p'] = total_scores[rouge_type]['p'] / num_pairs
        average_scores[rouge_type][
            'r'] = total_scores[rouge_type]['r'] / num_pairs
        average_scores[rouge_type][
            'f'] = total_scores[rouge_type]['f'] / num_pairs

    return average_scores


def evaluate_rouge():
    """
    评测数据集结果的 ROUGE 分数

    一个是 poster 的主要章节的文本，另一个是 ideal_answer
    """
    dataset = "medquad"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    min_id = 1
    max_id = 200

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    candidates = []
    references = []
    for item in query_data:
        query_id = item["id"]
        subqueries = item["subqueries"]

        # # bioasq, 将 ideal_answer 从 list 转为 str
        # ideal_answer = item["ideal_answer"][0]

        # medquad
        ideal_answer = item["ans"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        references.append(ideal_answer)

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

        candidates.append(poster_text)

    # print("candidates len:", len(candidates))
    # print("references len:", len(references))

    avg_scores = calculate_average_rouge_scores(candidates, references)
    # 打印格式化的结果
    print("\n" + "=" * 50)
    print("             AVERAGE ROUGE SCORES")
    print("=" * 50)

    for rouge_type, scores in avg_scores.items():
        print(f"{rouge_type.upper()}:")
        print(f"  - Average Recall:    {scores['r']:.4f}")
        print(f"  - Average Precision: {scores['p']:.4f}")
        print(f"  - Average F-measure: {scores['f']:.4f}")
        print("-" * 30)


def ad_evaluate_rouge():
    """
    评测 ad 数据集结果的 ROUGE 分数

    一个是 poster 的主要章节的文本，另一个是 ideal_answer
    """
    dataset = "medquad_ad"
    query_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
    min_id = 1
    max_id = 200

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    candidates = []
    references = []
    for item in query_data:
        query_id = item["id"]

        # # bioasq_ad, 将 ideal_answer 从 list 转为 str
        # ideal_answer = item["ideal_answer"][0]

        # medquad_ad
        ideal_answer = item["ans"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        references.append(ideal_answer)

        poster_text = ""
        section_content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content.json"

        if os.path.exists(section_content_file):
            with open(section_content_file, "r", encoding="utf-8") as f:
                section_data = json.load(f)

            points_text = ""
            for point in section_data.get("bullet_points", []):
                points_text += point + " "

            poster_text += section_data.get("title", "") + "\n"
            poster_text += section_data.get("summary", "") + "\n"
            poster_text += points_text + "\n"

        candidates.append(poster_text)

    # print("candidates len:", len(candidates))
    # print("references len:", len(references))

    avg_scores = calculate_average_rouge_scores(candidates, references)
    # 打印格式化的结果
    print("\n" + "=" * 50)
    print("             AVERAGE ROUGE SCORES")
    print("=" * 50)

    for rouge_type, scores in avg_scores.items():
        print(f"{rouge_type.upper()}:")
        print(f"  - Average Recall:    {scores['r']:.4f}")
        print(f"  - Average Precision: {scores['p']:.4f}")
        print(f"  - Average F-measure: {scores['f']:.4f}")
        print("-" * 30)


def llm_evaluate_rouge():
    """
    llm 直接回答问题, 评估其 ROUGE 分数
    """
    dataset = "bioasq"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    min_id = 1
    max_id = 1130

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    candidates = []
    references = []
    for item in query_data:
        query_id = item["id"]
        subqueries = item["subqueries"]

        # bioasq, 将 ideal_answer 从 list 转为 str
        ideal_answer = item["ideal_answer"][0]

        # # medquad
        # ideal_answer = item["ans"]

        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        references.append(ideal_answer)

        poster_text = ""
        content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content_llm.json"

        if not os.path.exists(content_file):
            continue
        with open(content_file, "r", encoding="utf-8") as f:
            section_data = json.load(f)

        # section_data 是一个 dict, 键为 introduction, mechanism, application, challenges
        for aspect, section_text in section_data.items():
            poster_text += f"{aspect.capitalize()}:\n{section_text}\n"

        candidates.append(poster_text)

    # print("candidates len:", len(candidates))
    # print("references len:", len(references))

    avg_scores = calculate_average_rouge_scores(candidates, references)
    # 打印格式化的结果
    print("\n" + "=" * 50)
    print("             AVERAGE ROUGE SCORES")
    print("=" * 50)

    for rouge_type, scores in avg_scores.items():
        print(f"{rouge_type.upper()}:")
        print(f"  - Average Recall:    {scores['r']:.4f}")
        print(f"  - Average Precision: {scores['p']:.4f}")
        print(f"  - Average F-measure: {scores['f']:.4f}")
        print("-" * 30)


def main():
    """
    主函数
    """
    # evaluate_rouge()
    # ad_evaluate_rouge()
    llm_evaluate_rouge()


if __name__ == "__main__":
    main()
