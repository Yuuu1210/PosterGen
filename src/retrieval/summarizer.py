"""
调用 llm 过滤出与 query 相关的 text 和 image
"""
import json
import os

from src.llm_clients import doubao_client, doubao_vis_client

llm = doubao_client.DoubaoClient()
llm_vis = doubao_vis_client.DoubaoVisClient()


def filter_text(dataset: str, query_id: int, aspect: str,
                subquery: str) -> list[dict]:
    """
    相关性过滤 text.json 中的文本内容

    text.json 中为 top32 的 chunk

    Returns:
        list[dict]: dict 键包含 type, summary
    """
    text_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/text.json"

    if not os.path.exists(text_file):
        print(f"Text file {text_file} does not exist.")
        return []

    with open(text_file, "r", encoding="utf-8") as f:
        text_data = json.load(f)

    print("processing texts...")
    results = []
    for text_item in text_data:
        response = llm.is_chunk_relevant(subquery, text_item["chunk"])

        if float(response.get("score", 0)) >= 0.5 and response.get("relevant"):
            results.append({
                "type": "text",
                "chunk": text_item["chunk"],
                "source": text_item["source"],
                "source_type": text_item["source_type"],
            })

    return results


def filter_text_wo_aspect(dataset: str, query_id: int,
                          query: str) -> list[dict]:
    """
    相关性过滤 text.json 中的文本内容

    text.json 中为 top32 的 chunk

    Returns:
        list[dict]: dict 键包含 type, summary
    """
    text_file = f"./experiments/{dataset}/retrieval/{query_id}/text.json"

    if not os.path.exists(text_file):
        print(f"Text file {text_file} does not exist.")
        return []

    with open(text_file, "r", encoding="utf-8") as f:
        text_data = json.load(f)

    print("processing texts...")
    results = []
    for text_item in text_data:
        response = llm.is_chunk_relevant(query, text_item["chunk"])

        if float(response.get("score", 0)) >= 0.5 and response.get("relevant"):
            results.append({
                "type": "text",
                "chunk": text_item["chunk"],
                "source": text_item["source"],
                "source_type": text_item["source_type"],
            })

    return results


def filter_image(dataset: str, query_id: int, aspect: str,
                 subquery: str) -> list[dict]:
    """
    相关性过滤 image.json 中的图片内容

    image.json 中为 top10 的 image

    Returns:
        list[dict]: dict 键包含 type, title, path
    """
    image_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/image.json"
    if not os.path.exists(image_file):
        print(f"Image file {image_file} does not exist.")
        return []

    with open(image_file, "r", encoding="utf-8") as f:
        image_data = json.load(f)

    print("processing images...")
    results = []
    for image in image_data:
        response = llm_vis.is_image_relevant(subquery, image)

        if float(response.get("score", 0)) >= 0.5 and response.get("relevant"):
            results.append({
                "type": "image",
                "desc": response.get("desc", ""),
                "title": image["title"],
                "path": image["path"],
            })

    return results


def filter_image_wo_aspect(dataset: str, query_id: int,
                           query: str) -> list[dict]:
    """
    相关性过滤 image.json 中的图片内容

    image.json 中为 top10 的 image

    Returns:
        list[dict]: dict 键包含 type, title, path
    """
    image_file = f"./experiments/{dataset}/retrieval/{query_id}/image.json"
    if not os.path.exists(image_file):
        print(f"Image file {image_file} does not exist.")
        return []

    with open(image_file, "r", encoding="utf-8") as f:
        image_data = json.load(f)

    print("processing images...")
    results = []
    for image in image_data:
        response = llm_vis.is_image_relevant(query, image)

        if float(response.get("score", 0)) >= 0.5 and response.get("relevant"):
            results.append({
                "type": "image",
                "desc": response.get("desc", ""),
                "title": image["title"],
                "path": image["path"],
            })

    return results


def nd_filter():
    """
    对数据集的 text, image 进行过滤, narrative driven 使用
    """
    dataset = "bnpb"
    query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    for item in query_data:
        query_id = item["id"]
        subqueries = item["subqueries"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        for aspect, subquery in subqueries.items():
            print(f"processing query {query_id} aspect {aspect}")
            results = filter_text(dataset, query_id, aspect, subquery)
            results.extend(filter_image(dataset, query_id, aspect, subquery))

            if len(results) == 0:
                continue

            evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/evidence.json"
            with open(evidence_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=4)


def ad_filter():
    """
    对 AD 数据集的 text, image 进行过滤
    """
    dataset = "bnpb_ad"
    query_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    for item in query_data:
        query_id = item["id"]
        query = item["query"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        print(f"processing query {query_id}")
        results = filter_text_wo_aspect(dataset, query_id, query)
        results.extend(filter_image_wo_aspect(dataset, query_id, query))

        if len(results) == 0:
            continue

        evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/evidence.json"
        with open(evidence_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)


def main():
    """
    主函数
    """
    # nd_filter()
    ad_filter()


if __name__ == "__main__":
    main()
