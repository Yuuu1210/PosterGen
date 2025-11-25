"""
测试代码

尽量不用 logger, 避免与正在运行的 py 文件占用日志文件
"""
import json
import os
import random


def find_perfect_bioasq_example():
    """
    找到一个 bioasq 问题, introduction, mechanism, application, challenges 都存在 evidence.json
    """
    min_id = 1
    max_id = 100

    perfect_example_ids = []
    for query_id in range(min_id, max_id + 1):
        retrieval_dir = f"./experiments/bioasq/retrieval/{query_id}/"
        is_perfect_example = True

        for aspect in [
                "introduction", "mechanism", "application", "challenges"
        ]:
            aspect_dir = f"{retrieval_dir}/{aspect}/"
            evidence_file = os.path.join(aspect_dir, "evidence.json")

            if not os.path.exists(evidence_file):
                is_perfect_example = False
                break

        if is_perfect_example:
            perfect_example_ids.append(query_id)

    print("perfect_example_ids:", perfect_example_ids)


def get_random_ids(min_id, max_id, count):
    """
    从一个给定的ID范围内随机抽取指定数量的唯一ID。

    参数:
    min_id (int): ID范围的起始值 (包含)
    max_id (int): ID范围的结束值 (包含)
    count (int): 需要抽取的ID数量

    返回:
    list: 包含随机ID的列表。
          如果无法抽取足够数量的ID，则会引发ValueError。
    """
    # 首先，检查ID总数是否足够进行抽样
    total_ids_available = max_id - min_id + 1
    if total_ids_available < count:
        raise ValueError(f"错误：无法抽取 {count} 个ID，因为从 {min_id} 到 {max_id} "
                         f"总共只有 {total_ids_available} 个可用ID。")

    # 定义ID的总体范围
    id_population = range(min_id, max_id + 1)

    # 从总体范围中随机抽取 `count` 个唯一的ID
    random_ids = random.sample(id_population, count)

    return random_ids


def main():
    """
    主程序入口
    """
    # find_perfect_bioasq_example()
    print(sorted(get_random_ids(1, 1130, 50)))


if __name__ == "__main__":
    main()
