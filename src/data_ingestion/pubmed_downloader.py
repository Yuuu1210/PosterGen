"""
根据 pubmed query, 在 pubmed 中下载论文

注意: autodl 的加速工具不太行, 建议使用 autodl-ssh-tool 开 vpn
"""
import json
import os
import shutil
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

import settings
from src.llm_clients import doubao_client
from src.utils import logger_config

llm = doubao_client.DoubaoClient()
logger = logger_config.get_logger(__name__)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/91.0.4472.124 Safari/537.36",
    "Accept": "application/pdf",
})


def fetch_pmids_by_pubmed_query():
    """
    通过 pubmed query 获取 pmid
    """
    dataset = "bnpb"
    query_file = f"./experiments/{dataset}/jsons/doubao_rewritten_query.json"
    pmid_file = f"./experiments/{dataset}/jsons/doubao_pmid.json"
    # 限制 query_id 在 [mid_id, max_id] 之间
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    if os.path.exists(pmid_file):
        with open(pmid_file, "r", encoding="utf-8") as f:
            pmid_data = json.load(f)

        # 键是 query_id，值是包含 id/query/pmids 的字典
        id_and_info = {item["id"]: item for item in pmid_data}
    else:
        id_and_info = {}

    for item in query_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        query = item["query"]
        pubmed_queries = item["pubmed_queries"]

        for aspect, pubmed_keywords in pubmed_queries.items():
            if not pubmed_keywords:
                logger.warning("No keywords for query %s aspect %s", query_id,
                               aspect)
                continue

            logger.info("processing query %s %s", query_id, aspect)
            # 将 pubmed_keywords 转换为 AND 连接的字符串
            pubmed_query = " AND ".join(pubmed_keywords)
            pmids = search_pubmed_by_query(pubmed_query)

            # 初始化或更新条目
            if query_id not in id_and_info:
                id_and_info[query_id] = {
                    "id": query_id,
                    "query": query,
                    # "ideal_answer": item["ideal_answer"],
                    "pmids": {}
                }
            # 使用 aspect 作为键
            id_and_info[query_id]["pmids"][aspect] = pmids

            # 最终转换为 List[dict]
            result_list = list(id_and_info.values())

            with open(pmid_file, "w", encoding="utf-8") as f:
                json.dump(result_list, f, indent=4, ensure_ascii=False)


def ad_fetch_pmids_by_pubmed_query():
    """
    通过 pubmed query 获取 pmid
    """
    dataset = "bnpb_ad"
    query_file = f"./experiments/{dataset}/jsons/doubao_rewritten_query.json"
    pmid_file = f"./experiments/{dataset}/jsons/doubao_pmid.json"
    # 限制 query_id 在 [mid_id, max_id] 之间
    min_id = 1
    max_id = 149

    with open(query_file, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    if os.path.exists(pmid_file):
        with open(pmid_file, "r", encoding="utf-8") as f:
            pmid_data = json.load(f)

        # 键是 query_id，值是包含 id/query/pmids 的字典
        id_and_info = {item["id"]: item for item in pmid_data}
    else:
        id_and_info = {}

    for item in query_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        query = item["query"]
        pubmed_queries = item["pubmed_queries"]
        logger.info("processing query %s", query_id)

        pubmed_query = " AND ".join(pubmed_queries)
        # print("pubmed_query:", pubmed_query)
        pmids = search_pubmed_by_query(pubmed_query)

        # 初始化或更新条目
        if query_id not in id_and_info:
            id_and_info[query_id] = {
                "id": query_id,
                "query": query,
                "pmids": []
            }
        id_and_info[query_id]["pmids"].extend(pmids)
        id_and_info[query_id]["pmids"] = list(
            set(id_and_info[query_id]["pmids"]))  # 原地去重

        # 最终转换为 List[dict]
        result_list = list(id_and_info.values())

        with open(pmid_file, "w", encoding="utf-8") as f:
            json.dump(result_list, f, indent=4, ensure_ascii=False)


def search_pubmed_by_query(query: str) -> list[str]:
    """
    (Helper) 根据 query 在 pubmed 中搜索并返回 pmids
    """
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    query += " AND medline[sb] AND pubmed pmc open access[filter]"

    # esearch参数, more info: https://www.ncbi.nlm.nih.gov/books/NBK25499/
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": settings.PUBMED_API_RETMAX,
        "retmode": "json",
        "sort": "relevance",  # 按相关性排序
        "datetype": "pdat",  # 指定日期类型为发表日期
        "reldate": 5 * 365,  # 限制为最近 N 天内发表
        "api_key": settings.NCBI_API_KEY,
        "email": settings.NCBI_EMAIL,
    }

    time.sleep(1)  # 避免请求过于频繁
    response = session.get(esearch_url, params=params)
    results = response.json()

    # 返回pmid列表
    try:
        return results["esearchresult"]["idlist"]
    except KeyError as e:
        logger.error("error: %s", e)
        logger.info("response content: %s", results)
        return []


def get_pubmed_metadata():
    """
    根据 pmid 获取 PubMed 元数据 (PMCID/DOI/标题/摘要)
    """
    dataset = "bnpb_ad"
    pmid_file = f"./experiments/{dataset}/jsons/doubao_pmid.json"
    metadata_file = f"./experiments/{dataset}/jsons/pubmed_metadata.json"
    min_id = 1
    max_id = 149

    # 初始化元数据存储结构
    if os.path.exists(metadata_file):
        with open(metadata_file, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = {}

    # 配置HTTP适配器（自动重试）
    session.mount('https://', HTTPAdapter(max_retries=3))

    with open(pmid_file, "r", encoding="utf-8") as f:
        pmid_data = json.load(f)

    for item in pmid_data:
        query_id = item["id"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        # # nd 版本, pmids 是 dict
        # pmids_dict = item["pmids"]
        # pmids = []
        # for aspect_pmids in pmids_dict.values():
        #     pmids.extend(aspect_pmids)

        # ad 版本，pmids 是列表
        pmids = item["pmids"]

        # 跳过空PMID列表和非列表类型（确保数据格式）
        if not isinstance(pmids, list) or len(pmids) == 0:
            logger.warning("Invalid PMIDs for query %s: %s", query_id,
                           str(pmids))
            continue

        logger.info("Processing query %s with %d PMIDs", query_id, len(pmids))

        params = {
            'db': 'pubmed',
            'id': ','.join(map(str, pmids)),  # 确保PMID为字符串
            'retmode': 'xml',
            "api_key": settings.NCBI_API_KEY,
            "email": settings.NCBI_EMAIL,
        }

        try:
            # 精确控制请求间隔（符合NCBI API政策）
            time.sleep(0.5)
            response = session.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params=params,
                timeout=(3, 30))
            response.raise_for_status()

            # 解析并更新元数据
            result = parse_xml_get_metadata(response.content, result)
            # 实时保存结果（每次请求后保存）
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=4, ensure_ascii=False)

        except requests.exceptions.RequestException as e:
            logger.error("Query %s failed: %s", query_id, str(e))
            continue


def parse_xml_get_metadata(xml_content: bytes, result: dict) -> dict:
    """
    解析 PubMed XML 数据
    """
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as e:
        logger.error("XML parsing failed: %s", str(e))
        return result

    for article in root.findall('.//PubmedArticle'):
        # PMID 提取
        pmid_elem = article.find('.//MedlineCitation/PMID')
        if pmid_elem is None or not pmid_elem.text:
            continue
        pmid = pmid_elem.text.strip()

        # 初始化记录
        current_info = result.get(pmid, {
            'doi': None,
            'pmcid': None,
            'title': None,
            'abstract': None
        })

        # 提取标题（处理可能的内联标签）
        title_elem = article.find('.//ArticleTitle')
        if title_elem is not None:
            # 合并所有文本内容（包括子元素文本）
            current_info['title'] = ''.join(title_elem.itertext()).strip()

        # 提取摘要（结构化处理）
        abstract_elem = article.find('.//Abstract')
        if abstract_elem is not None:
            abstract_parts = []
            for text_elem in abstract_elem.findall('.//AbstractText'):
                # 处理带标签的段落
                label = text_elem.get('Label')
                text = ''.join(text_elem.itertext()).strip()

                if label:
                    # 检查标签是否已包含在文本中
                    if not text.lower().startswith(label.lower()):
                        text = f"{label}: {text}"
                abstract_parts.append(text)

            current_info['abstract'] = '\n\n'.join(
                abstract_parts) if abstract_parts else None

        # 提取标识符（保持原有逻辑）
        pubmed_data = article.find('.//PubmedData')
        if pubmed_data is not None:
            id_list = pubmed_data.find('.//ArticleIdList')
            if id_list is not None:
                for id_elem in id_list.findall('ArticleId'):
                    id_type = id_elem.get('IdType', '').lower()
                    text = id_elem.text.strip()

                    if id_type == 'doi' and not current_info['doi']:
                        current_info['doi'] = text
                    elif id_type == 'pmc':
                        pmcid = text.upper()
                        if not pmcid.startswith('PMC'):
                            pmcid = f"PMC{pmcid}"
                        current_info['pmcid'] = pmcid

        # 备选PMCID提取
        if not current_info['pmcid']:
            article_elem = article.find('.//Article')
            if article_elem is not None:
                pmc_elem = article_elem.find('.//ArticleId[@IdType="pmc"]')
                if pmc_elem is not None and pmc_elem.text:
                    pmcid = pmc_elem.text.strip().upper()
                    current_info[
                        'pmcid'] = f"PMC{pmcid}" if not pmcid.startswith(
                            'PMC') else pmcid

        result[pmid] = current_info

    return result


def download_pdfs_from_pubmed():
    """
    下载 pdf
    """
    dataset = "bnpb"
    pmid_file = f"./experiments/{dataset}/jsons/doubao_pmid.json"
    metadata_file = f"./experiments/{dataset}/jsons/pubmed_metadata.json"
    # 限制 query_id 在 [mid_id, max_id] 之间
    min_id = 1
    max_id = 149

    with open(pmid_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    for item in data:
        query_id = item["id"]
        query = item["query"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        for aspect, aspect_pmids in item["pmids"].items():
            logger.info("processing query %s aspect %s", query_id, aspect)

            if not aspect_pmids:
                logger.warning("No PMIDs for query %s aspect %s", query_id,
                               aspect)
                continue

            for pmid in aspect_pmids:
                if pmid not in metadata:
                    continue

                title = metadata[pmid]["title"]
                abstract = metadata[pmid]["abstract"]
                pmcid = metadata[pmid]["pmcid"]

                if not llm.is_paper_relevant(query, aspect, title,
                                             abstract)["relevant"]:
                    continue

                logger.info("downloading pdf for %s", pmid)
                save_dir = f"./experiments/{dataset}/docs/{query_id}/{aspect}/"
                pdf_file = f"{save_dir}/PMID{pmid}.pdf"
                # 确保 save_dir 存在
                os.makedirs(save_dir, exist_ok=True)
                if pmcid:
                    download_pdf_by_pmcid(pdf_file, pmcid)


def ad_download_pdfs_from_pubmed():
    """
    下载 pdf
    """
    dataset = "bnpb_ad"
    pmid_file = f"./experiments/{dataset}/jsons/doubao_pmid.json"
    metadata_file = f"./experiments/{dataset}/jsons/pubmed_metadata.json"
    # 限制 query_id 在 [mid_id, max_id] 之间
    min_id = 1
    max_id = 149

    with open(pmid_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    for item in data:
        query_id = item["id"]
        query = item["query"]
        pmids = item["pmids"]
        if query_id < min_id:
            continue
        if query_id > max_id:
            break

        logger.info("processing query %s", query_id)
        if not pmids:
            logger.warning("No PMIDs for query %s", query_id)
            continue

        for pmid in pmids:
            if pmid not in metadata:
                continue

            title = metadata[pmid]["title"]
            abstract = metadata[pmid]["abstract"]
            pmcid = metadata[pmid]["pmcid"]

            if not llm.ad_is_paper_relevant(query, title, abstract)["relevant"]:
                continue

            logger.info("downloading pdf for %s", pmid)
            save_dir = f"./experiments/{dataset}/docs/{query_id}/"
            pdf_file = f"{save_dir}/PMID{pmid}.pdf"
            # 确保 save_dir 存在
            os.makedirs(save_dir, exist_ok=True)
            if pmcid:
                download_pdf_by_pmcid(pdf_file, pmcid)


def download_pdf_by_pmcid(pdf_file: str, pmcid: str):
    """
    尝试通过 pmcid 下载论文 pdf
    """
    filename_with_ext = os.path.basename(pdf_file)
    pmid = filename_with_ext[len("PMID"):-len(".pdf")]

    # 检查pdf是否已存在
    if os.path.exists(pdf_file):
        logger.info("PMID %s: Skip download, PDF already exists at %s", pmid,
                    pdf_file)
        return True  # 已存在，视为成功

    # 1. 获取包含 tgz 链接的 XML
    logger.info("PMID %s: Fetching download info for PMCID %s", pmid, pmcid)
    fcgi_url = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
    params_fcgi = {'id': pmcid}
    try:
        response_fcgi = session.get(fcgi_url, params=params_fcgi, timeout=60)
        response_fcgi.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error("PMID %s: Failed to fetch OA info for PMCID %s. Error: %s",
                     pmid, pmcid, e)
        return False

    # 2. 解析 XML 找到 tgz 链接
    try:
        root = ET.fromstring(response_fcgi.content)
        tgz_link_node = root.find(".//link[@format='tgz']")
        if tgz_link_node is None:
            # 尝试查找 PDF 链接作为备选
            pdf_link_node = root.find(".//link[@format='pdf']")
            if pdf_link_node is not None:
                # 如果有直接的 PDF 链接，这是一个更简单的情况，但您的原始代码没有处理
                # 这里暂时只记录，仍然走 tgz 流程或者可以扩展此部分
                logger.warning(
                    "PMID %s: Found a direct PDF link, but tgz link is missing. XML: %s",
                    pmid, response_fcgi.text)
            else:
                logger.error(
                    "PMID %s: Could not find tgz or pdf download link in the response. PMCID might be invalid or has no OA file.",
                    pmid)
            return False

        tgz_url = tgz_link_node.attrib['href']
        # 修正 FTP URL 为 HTTPS
        if tgz_url.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
            tgz_url = tgz_url.replace("ftp://ftp.ncbi.nlm.nih.gov/",
                                      "https://ftp.ncbi.nlm.nih.gov/", 1)
        logger.info("PMID %s: Found .tar.gz URL: %s", pmid, tgz_url)

    except ET.ParseError as e:
        logger.error("PMID %s: Failed to parse XML response. Error: %s", pmid,
                     e)
        return False

    # 3. 下载 .tar.gz 文件并解压
    with tempfile.TemporaryDirectory(prefix=f"PMID{pmid}_") as tmp_dir_path:
        tgz_filename = os.path.join(tmp_dir_path, f"{pmid}.tar.gz")

        # 3.1. 下载 .tar.gz 文件，带进度条
        try:
            response_tgz = session.get(tgz_url, stream=True,
                                       timeout=180)  # timeout for connection
            response_tgz.raise_for_status()

            # 从响应头中获取文件大小
            max_size_mb = 50
            total_size_bytes = int(response_tgz.headers.get(
                'content-length', 0))
            max_size_bytes = max_size_mb * 1024 * 1024

            # 检查文件大小是否超过阈值
            if total_size_bytes > 0 and total_size_bytes > max_size_bytes:
                # 文件过大，记录日志并跳过
                file_size_mb = total_size_bytes / (1024 * 1024)
                logger.warning(
                    "PMID %s: Skipping download. File size (%.2f MB) exceeds the limit of %d MB.",
                    pmid, file_size_mb, max_size_mb)
                return False  # 返回 False 表示下载失败/跳过

            logger.info("PMID %s: Starting to download .tar.gz file...", pmid)

            # 获取文件总大小用于进度条
            total_size = int(response_tgz.headers.get('content-length', 0))
            block_size = 1024  # 1 KB

            with open(tgz_filename, 'wb') as f_tgz, tqdm(
                    total=total_size,
                    unit='iB',
                    unit_scale=True,
                    desc=f"Downloading PMID {pmid}") as pbar:
                for chunk in response_tgz.iter_content(chunk_size=block_size):
                    f_tgz.write(chunk)
                    pbar.update(len(chunk))

            if total_size != 0 and pbar.n != total_size:
                logger.warning(
                    "PMID %s: Downloaded size does not match content-length.",
                    pmid)

            logger.info("PMID %s: Successfully downloaded .tar.gz file.", pmid)

        except requests.exceptions.RequestException as e_tgz_dl:
            logger.error("PMID %s: Failed to download .tar.gz file. Error: %s",
                         pmid, e_tgz_dl)
            return False

        # 3.2. 解压 .tar.gz 文件
        try:
            logger.info("PMID %s: Extracting PDF from .tar.gz file...", pmid)
            with tarfile.open(tgz_filename, "r:gz") as tar:
                pdf_files_in_tar = [
                    m for m in tar.getmembers()
                    if m.isfile() and m.name.lower().endswith('.pdf')
                ]

                if not pdf_files_in_tar:
                    logger.error(
                        "PMID %s: No PDF file found in the downloaded .tar.gz archive.",
                        pmid)
                    return False

                # 选择要解压的PDF
                pdf_member_to_extract = pdf_files_in_tar[0]
                if len(pdf_files_in_tar) > 1:
                    logger.warning(
                        "PMID %s: Found multiple PDFs: %s. Selecting the most likely one.",
                        pmid, [m.name for m in pdf_files_in_tar])
                    # 尝试寻找包含 'article' 或与 pmid/pmcid 相关的名字
                    for member in pdf_files_in_tar:
                        if 'article' in member.name.lower(
                        ) or pmid in member.name or pmcid in member.name:
                            pdf_member_to_extract = member
                            break

                logger.info("PMID %s: Selected PDF '%s' for extraction.", pmid,
                            pdf_member_to_extract.name)
                tar.extract(pdf_member_to_extract, path=tmp_dir_path)
                extracted_pdf_path_in_tmp = os.path.join(
                    tmp_dir_path, pdf_member_to_extract.name)

                # 3.3. 移动文件到最终位置
                if os.path.exists(extracted_pdf_path_in_tmp):
                    shutil.move(extracted_pdf_path_in_tmp, pdf_file)
                    logger.info("PMID %s: PDF successfully saved to %s", pmid,
                                pdf_file)
                    return True
                else:
                    logger.error(
                        "PMID %s: Failed to find the extracted PDF at %s", pmid,
                        extracted_pdf_path_in_tmp)
                    return False
        except tarfile.TarError as e:
            logger.error(
                "PMID %s: Failed to extract .tar.gz file. It may be corrupted. Error: %s",
                pmid, e)
            return False
        except Exception as e:
            logger.error(
                "PMID %s: An unexpected error occurred during extraction/move. Error: %s",
                pmid, e)
            return False


def main():
    """
    主程序入口
    """
    # fetch_pmids_by_pubmed_query()
    # ad_fetch_pmids_by_pubmed_query()

    # get_pubmed_metadata()

    # download_pdfs_from_pubmed()
    ad_download_pdfs_from_pubmed()


if __name__ == "__main__":
    main()
