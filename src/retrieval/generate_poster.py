"""
根据 RAG 内容生成 poster
"""
import json
import os
import re

from src.llm_clients import doubao_client

llm = doubao_client.DoubaoClient()


def escape_latex(text):
    """
    转义字符串中的 LaTeX 特殊字符。
    """
    if not isinstance(text, str):
        return ""
    # 替换规则字典
    replacements = {
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
        '\\': r'\textbackslash{}',
        '[': r'{[}',
        ']': r'{]}'
    }
    # 使用正则表达式进行一次性替换
    # 这个正则表达式会匹配所有需要替换的键
    regex = re.compile('|'.join(re.escape(key) for key in replacements.keys()))
    return regex.sub(lambda match: replacements[match.group(0)], text)


def remove_figure_prefix(caption: str):
    """
    由于 latex 中的 figure caption 不需要 "Figure 1:" 前缀, 因此移除
    """
    # 使用正则表达式匹配 "Figure" 或 "Fig" (忽略大小写), 后面跟一个或多个空格,
    # 然后是一个或多个数字, 接着是一个冒号和可选的空格。
    # re.IGNORECASE 使得匹配不区分大小写
    pattern = re.compile(r'^(figure|fig)\.?\s+\d+[:\.]\s*', re.IGNORECASE)

    # 使用 re.sub() 将匹配到的前缀替换为空字符串
    return pattern.sub('', caption)


def generate_header_latex(
    title="Your Poster Title",
    # author="Author One \\inst{1} \\and Author Two \\inst{2}",
    # institute="\\inst{1} Your Institute \\samelineand \\inst{2} Another Institute",
    # logo_left_path="logos/ppgca-logo.png",
    # logo_right_path="logos/utfpr-logo.png"
):
    """
    生成 Poster 的头部 LaTeX 代码，包括文档设置、标题、作者等。
    """
    # # 确保 logos 文件夹存在，如果不存在则创建
    # if not os.path.exists('logos'):
    #     os.makedirs('logos')
    #     print("Created 'logos' directory. Please add your logo files there.")

    # % ====================
    # % Title
    # % ====================

    # \\title{{{title}}}
    # \\author{{{author}}}
    # \\institute[shortinst]{{{institute}}}

    # % ====================
    # % Logo (optional)
    # % ====================
    # \\logoleft{{\\includegraphics[height=3.5cm]{{{logo_left_path}}}}}
    # \\logoright{{\\includegraphics[height=2.5cm]{{{logo_right_path}}}}}

    # 模板的 Preamble 部分
    header = f"""
\\documentclass[final]{{beamer}}

% ====================
% Packages
% ====================

\\usepackage[T1]{{fontenc}}
\\usepackage{{lmodern}}
\\usepackage[orientation=portrait,size=a2,scale=1.15]{{beamerposter}}
\\usetheme{{gemini}}
\\usecolortheme{{nott}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{tikz}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.14}}
\\usepackage{{anyfontsize}}
\\usepackage{{hyperref}} % For clickable links in references

% ====================
% Lengths
% ====================

\\newlength{{\\sepwidth}}
\\newlength{{\\colwidth}}
\\setlength{{\\sepwidth}}{{0.025\\paperwidth}}
\\setlength{{\\colwidth}}{{0.45\\paperwidth}}

\\newcommand{{\\separatorcolumn}}{{\\begin{{column}}{{\\sepwidth}}\\end{{column}}}}

% ====================
% Title
% ====================

\\title{{{title}}}

% ====================
% Logo (optional)
% ====================

% ====================
% Body
% ====================

\\begin{{document}}
\\begin{{frame}}[t]
\\begin{{columns}}[t]
\\separatorcolumn

\\begin{{column}}{{\\colwidth}}
"""
    return header


def generate_section_latex(dataset: str, query_id: int, aspect: str,
                           subquery: str):
    """
    为每个 aspect 生成一个 LaTeX block。
    从对应的 evidence.json 文件读取内容。
    """
    evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/evidence.json"
    if not os.path.exists(evidence_file):
        return ""
    with open(evidence_file, 'r', encoding='utf-8') as f:
        evidence_data = json.load(f)

    # 保存 section_content.json, 用于后续实验
    content_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/section_content.json"
    if not os.path.exists(content_file):
        # section 为 dict, 键包括 title: str, summary: str, bullet_points: list[str], images: list[dict]
        section_content = llm.generate_section_content(
            subquery, evidence_data)["section_content"]

        with open(content_file, 'w', encoding='utf-8') as f:
            json.dump(section_content, f, ensure_ascii=False, indent=4)
    else:
        with open(content_file, 'r', encoding='utf-8') as f:
            section_content = json.load(f)

    # 1. 获取并转义标题 (如果标题不存在，则提供一个默认值)
    title = escape_latex(section_content.get('title', 'Untitled Section'))

    # 开始构建 block 环境
    latex_string = f"\\begin{{block}}{{{title}}}\n"

    # 2. 添加核心叙述 (summary)
    summary = escape_latex(section_content.get('summary', ''))
    if summary:
        latex_string += f"{summary}\n\n"

    # 3. 添加关键点列表 (bullet_points)
    bullet_points = section_content.get('bullet_points', [])
    if bullet_points:
        latex_string += "\\begin{itemize}\n"
        for point in bullet_points:
            escaped_point = escape_latex(point)
            latex_string += f"  \\item {escaped_point}\n"
        latex_string += "\\end{itemize}\n\n"

    # 4. 添加图片 (images)
    # 将图片放在列表之后，通常视觉效果更好
    images = section_content.get('images', [])
    if images:
        for image_data in images:
            # # 在 overleaf 中, 需要转换 image path
            # # original_path 是图片在 autodl 中的 path
            # original_path = image_data.get('path')
            # # 将图片在 autodl 中的 path 转化为 latex 中的 path
            # images_index = original_path.find("images/")
            # sub_path = original_path[images_index:]
            # path = "./" + sub_path

            # 在 autodl 中, 不需转换 image path
            path = image_data.get('path')

            caption = escape_latex(
                remove_figure_prefix(image_data.get('caption', '')))

            if not path:
                print(f"Warning: Image entry found with no path. Skipping.")
                continue

            # 使用 figure 环境来包含图片和图注
            # [h!] 提示 LaTeX 尽量将图片放在“这里”
            # width=0.9\columnwidth 使图片宽度为栏宽的90%，适应双栏布局
            latex_string += f"""
                \\begin{{figure}}[h!]
                \\centering
                \\includegraphics[width=0.9\\columnwidth]{{{path}}}
                \\caption{{{caption}}}
                \\end{{figure}}
            """

    # 结束 block 环境
    latex_string += "\\end{block}\n\n"

    return latex_string


def generate_section_latex_wo_aspect(dataset: str, query_id: int, query: str):
    """
    为每个 aspect 生成一个 LaTeX block。
    从对应的 evidence.json 文件读取内容。
    """
    evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/evidence.json"
    if not os.path.exists(evidence_file):
        return ""
    with open(evidence_file, 'r', encoding='utf-8') as f:
        evidence_data = json.load(f)

    # 保存 section_content.json, 用于后续实验
    content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content.json"
    if not os.path.exists(content_file):
        # section 为 dict, 键包括 title: str, summary: str, bullet_points: list[str], images: list[dict]
        section_content = llm.generate_section_content(
            query, evidence_data)["section_content"]

        with open(content_file, 'w', encoding='utf-8') as f:
            json.dump(section_content, f, ensure_ascii=False, indent=4)
    else:
        with open(content_file, 'r', encoding='utf-8') as f:
            section_content = json.load(f)

    # 1. 获取并转义标题 (如果标题不存在，则提供一个默认值)
    title = escape_latex(section_content.get('title', 'Untitled Section'))

    # 开始构建 block 环境
    latex_string = f"\\begin{{block}}{{{title}}}\n"

    # 2. 添加核心叙述 (summary)
    summary = escape_latex(section_content.get('summary', ''))
    if summary:
        latex_string += f"{summary}\n\n"

    # 3. 添加关键点列表 (bullet_points)
    bullet_points = section_content.get('bullet_points', [])
    if bullet_points:
        latex_string += "\\begin{itemize}\n"
        for point in bullet_points:
            escaped_point = escape_latex(point)
            latex_string += f"  \\item {escaped_point}\n"
        latex_string += "\\end{itemize}\n\n"

    # 4. 添加图片 (images)
    # 将图片放在列表之后，通常视觉效果更好
    images = section_content.get('images', [])
    if images:
        for image_data in images:
            # # 在 overleaf 中, 需要转换 image path
            # # original_path 是图片在 autodl 中的 path
            # original_path = image_data.get('path')
            # # 将图片在 autodl 中的 path 转化为 latex 中的 path
            # images_index = original_path.find("images/")
            # sub_path = original_path[images_index:]
            # path = "./" + sub_path

            # 在 autodl 中, 不需转换 image path
            path = image_data.get('path')

            caption = escape_latex(
                remove_figure_prefix(image_data.get('caption', '')))

            if not path:
                print(f"Warning: Image entry found with no path. Skipping.")
                continue

            # 使用 figure 环境来包含图片和图注
            # [h!] 提示 LaTeX 尽量将图片放在“这里”
            # width=0.9\columnwidth 使图片宽度为栏宽的90%，适应双栏布局
            latex_string += f"""
                \\begin{{figure}}[h!]
                \\centering
                \\includegraphics[width=0.9\\columnwidth]{{{path}}}
                \\caption{{{caption}}}
                \\end{{figure}}
            """

    # 结束 block 环境
    latex_string += "\\end{block}\n\n"

    return latex_string


def generate_section_latex_llm(dataset: str, query_id: int, query: str):
    """
    llm 直接回答问题, 生成 LaTeX block。
    """
    # 保存 section_content.json, 用于后续实验
    content_file = f"./experiments/{dataset}/retrieval/{query_id}/section_content_llm.json"
    if not os.path.exists(content_file):
        # section 为 dict, 键包括 title: str, summary: str, bullet_points: list[str], images: list[dict]
        section_content = llm.answer_query(query)["answer"]

        with open(content_file, 'w', encoding='utf-8') as f:
            json.dump(section_content, f, ensure_ascii=False, indent=4)
    else:
        with open(content_file, 'r', encoding='utf-8') as f:
            section_content = json.load(f)

    section_latex = {}
    for aspect, section_text in section_content.items():
        title = f"{aspect.capitalize()}"
        latex_string = f"\\begin{{block}}{{{title}}}\n"
        latex_string += escape_latex(section_text)
        latex_string += "\\end{block}\n\n"

        section_latex[aspect] = latex_string

    return section_latex


def generate_references_latex(dataset: str, query_id: int,
                              sections_latex: dict):
    """
    调用 llm 判断 sections_latex 中的内容来自 evidence.json 中的哪些 references
    """
    # 获取所有可能的参考文献
    references = []
    for aspect, section_latex in sections_latex.items():
        evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/{aspect}/evidence.json"
        if not os.path.exists(evidence_file):
            continue

        with open(evidence_file, 'r', encoding='utf-8') as f:
            evidence_data = json.load(f)

        # llm 进行归因判断 ref
        section_ref = llm.attribute_section_references(
            section_latex, evidence_data)["references"]
        references.extend(section_ref)

    # print("references:", references)

    # 根据路径获取真正的 pdf title
    pdf_paths = set()
    # 首先获取所有的 references 的 path
    for item in references:
        if item["type"] == "text" and item["source_type"] != "textbook":
            pdf_paths.add(item["source"].split("/auto/")[0] + ".pdf")
        elif item["type"] == "text" and item["source_type"] == "textbook":
            pdf_paths.add(item["source"].split("/")[-1])
        elif item["type"] == "image":
            pdf_paths.add(item["path"].split('/auto/images/')[0] + ".pdf")

    # print("pdf_paths:", pdf_paths)

    # 通过 path 获取具体的 title
    titles = []
    pdf_paths = list(pdf_paths)
    for path in pdf_paths:
        if path.endswith(".txt"):
            titles.append(path.replace(".txt", ""))
            continue

        title = llm.get_title_from_pdf(path)["title"]

        if not title:
            continue
        titles.append(title)

    # print("titles:", titles)

    # titles 中为最后的参考文献列表
    if not titles:
        return None

    latex_string = "\\begin{block}{References}\n"
    latex_string += "\\footnotesize\n"  # 使用小号字体
    latex_string += "\\begin{itemize}\n"

    for title in titles:
        latex_string += f"    \\item {escape_latex(title)}\n"

    latex_string += "\\end{itemize}\n"
    latex_string += "\\end{block}\n\n"

    return latex_string


def ad_generate_references_latex(dataset: str, query_id: int,
                                 sections_latex: dict):
    """
    ad 版本, 没有 aspect
    """
    # 获取所有可能的参考文献
    references = []
    evidence_file = f"./experiments/{dataset}/retrieval/{query_id}/evidence.json"
    if not os.path.exists(evidence_file):
        return ""

    with open(evidence_file, 'r', encoding='utf-8') as f:
        evidence_data = json.load(f)

    # llm 进行归因判断 ref
    section_ref = llm.attribute_section_references(sections_latex,
                                                   evidence_data)["references"]
    references.extend(section_ref)

    # print("references:", references)

    # 根据路径获取真正的 pdf title
    pdf_paths = set()
    # 首先获取所有的 references 的 path
    for item in references:
        if item["type"] == "text" and item["source_type"] != "textbook":
            pdf_paths.add(item["source"].split("/auto/")[0] + ".pdf")
        elif item["type"] == "text" and item["source_type"] == "textbook":
            pdf_paths.add(item["source"].split("/")[-1])
        elif item["type"] == "image":
            pdf_paths.add(item["path"].split('/auto/images/')[0] + ".pdf")

    # print("pdf_paths:", pdf_paths)

    # 通过 path 获取具体的 title
    titles = []
    pdf_paths = list(pdf_paths)
    for path in pdf_paths:
        if path.endswith(".txt"):
            titles.append(path.replace(".txt", ""))
            continue

        title = llm.get_title_from_pdf(path)["title"]

        if not title:
            continue
        titles.append(title)

    # print("titles:", titles)

    # titles 中为最后的参考文献列表
    if not titles:
        return None

    latex_string = "\\begin{block}{References}\n"
    latex_string += "\\footnotesize\n"  # 使用小号字体
    latex_string += "\\begin{itemize}\n"

    for title in titles:
        latex_string += f"    \\item {escape_latex(title)}\n"

    latex_string += "\\end{itemize}\n"
    latex_string += "\\end{block}\n\n"

    return latex_string


def generate_footer_latex():
    """
    生成 Poster 的页脚和文档结束部分。
    """
    # 你的模板中 footer 是通过 \footercontent 定义的，在 header 中处理更合适。
    # 这里我们只负责关闭环境。
    footer = """
\\end{column} %
\\separatorcolumn
\\end{columns}
\\end{frame}
\\end{document}
"""
    return footer


def generate_future_directions_latex(query: str, sections_latex: dict):
    """
    通过幻觉生成 future directions 章节
    """
    # 产生猜想池
    future_directions_pool = []
    for i in range(3):
        future_directions = llm.generate_future_directions(
            query, sections_latex)["future_directions"]
        future_directions_pool.extend(future_directions)

    # 调用 llm 验证猜想
    validated_directions = []
    for future_directions in future_directions_pool:
        if llm.is_directions_valid(query, sections_latex,
                                   future_directions)["valid"]:
            validated_directions.append(future_directions)

    # 将所有猜想组织成连贯的话
    results_latex = llm.organize_future_directions(query,
                                                   validated_directions)["text"]

    latex_string = "\\begin{block}{Future Directions}\n"
    latex_string += escape_latex(results_latex)
    latex_string += "\\end{block}\n\n"
    return latex_string


def generate_poster_latex():
    """
    根据 rag 内容生成相应海报的 LaTeX 代码
    """
    example_ids = [
        38, 87, 89, 109, 132, 149, 154, 159, 177, 282, 288, 332, 519, 530, 535,
        567, 584, 586, 597, 598, 612, 706, 721, 736, 739, 741, 762, 770, 798,
        826, 828, 830, 837, 843, 888, 912, 918, 957, 964, 972, 975, 988, 1027,
        1049, 1059, 1077, 1091, 1103, 1112, 1128
    ]

    for eid in example_ids:
        dataset = "bioasq"
        query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
        tex_file = f"./experiments/{dataset}/latex/{eid}.tex"
        min_id = eid
        max_id = eid

        if os.path.exists(tex_file):
            continue

        with open(query_file, "r", encoding="utf-8") as f:
            query_data = json.load(f)

        for item in query_data:
            query_id = item["id"]
            query = item["query"]
            subqueries = item["subqueries"]
            if query_id < min_id:
                continue
            if query_id > max_id:
                break

            sections_latex = {
                "introduction": "",
                "mechanism": "",
                "application": "",
                "challenges": ""
            }
            for aspect, subquery in subqueries.items():
                print(f"processing query {query_id} aspect {aspect}")
                sections_latex[aspect] = generate_section_latex(
                    dataset, query_id, aspect, subquery)

            print("generate title...")
            poster_title = llm.generate_poster_title(
                query, sections_latex)["poster_title"]
            latex_code = generate_header_latex(poster_title)

            # 添加第一栏内容 (Introduction, Mechanism)
            latex_code += sections_latex.get("introduction", "")
            latex_code += sections_latex.get("mechanism", "")

            # --- 切换到第二栏 ---
            latex_code += "\\end{column}\n"
            latex_code += "\\separatorcolumn\n"
            latex_code += "\\begin{column}{\\colwidth}\n"

            # 添加第二栏内容 (Application, Challenges, Future Directions, References)
            latex_code += sections_latex.get("application", "")
            latex_code += sections_latex.get("challenges", "")
            print("generate future directions...")
            latex_code += generate_future_directions_latex(
                query, sections_latex)
            print("generate references...")
            references = generate_references_latex(dataset, query_id,
                                                   sections_latex)
            if references:
                latex_code += references

            # 生成 Footer 并结束文档
            latex_code += generate_footer_latex()

            os.makedirs(os.path.dirname(tex_file), exist_ok=True)
            with open(tex_file, 'w', encoding='utf-8') as f:
                f.write(latex_code)


def ad_generate_poster_latex():
    """
    根据 rag 内容生成相应海报的 LaTeX 代码
    """
    example_ids = [
        38, 87, 89, 109, 132, 149, 154, 159, 177, 282, 288, 332, 519, 530, 535,
        567, 584, 586, 597, 598, 612, 706, 721, 736, 739, 741, 762, 770, 798,
        826, 828, 830, 837, 843, 888, 912, 918, 957, 964, 972, 975, 988, 1027,
        1049, 1059, 1077, 1091, 1103, 1112, 1128
    ]

    for eid in example_ids:
        dataset = "bioasq_ad"
        query_file = f"./experiments/{dataset}/jsons/doubao_query_entities.json"
        tex_file = f"./experiments/bioasq/latex/{eid}_ad.tex"
        min_id = eid
        max_id = eid

        with open(query_file, "r", encoding="utf-8") as f:
            query_data = json.load(f)

        for item in query_data:
            query_id = item["id"]
            query = item["query"]

            if query_id < min_id:
                continue
            if query_id > max_id:
                break

            sections_latex = ""
            print(f"processing query {query_id}")
            sections_latex = generate_section_latex_wo_aspect(
                dataset, query_id, query)
            # print("sections_latex:", sections_latex)

            # 如果没有 sections_latex, 那么就无法生成 .tex 文件
            if not sections_latex:
                continue

            print("generate title...")
            poster_title = llm.generate_poster_title(
                query, sections_latex)["poster_title"]
            latex_code = generate_header_latex(poster_title)

            # ad 的方法是没有 aspect 的, 只有一个 section
            latex_code += sections_latex

            # --- 切换到第二栏 ---
            latex_code += "\\end{column}\n"
            latex_code += "\\separatorcolumn\n"
            latex_code += "\\begin{column}{\\colwidth}\n"

            print("generate future directions...")
            latex_code += generate_future_directions_latex(
                query, sections_latex)
            print("generate references...")
            latex_code += ad_generate_references_latex(dataset, query_id,
                                                       sections_latex)

            # 生成 Footer 并结束文档
            latex_code += generate_footer_latex()

            os.makedirs(os.path.dirname(tex_file), exist_ok=True)
            with open(tex_file, 'w', encoding='utf-8') as f:
                f.write(latex_code)


def llm_generate_poster_latex():
    """
    llm 直接回答问题, 生成相应海报的 LaTeX 代码
    """
    example_ids = [
        38, 87, 89, 109, 132, 149, 154, 159, 177, 282, 288, 332, 519, 530, 535,
        567, 584, 586, 597, 598, 612, 706, 721, 736, 739, 741, 762, 770, 798,
        826, 828, 830, 837, 843, 888, 912, 918, 957, 964, 972, 975, 988, 1027,
        1049, 1059, 1077, 1091, 1103, 1112, 1128
    ]

    for eid in example_ids:
        dataset = "bioasq"
        query_file = f"./experiments/{dataset}/jsons/doubao_subqueries.json"
        tex_file = f"./experiments/{dataset}/latex/{eid}_llm.tex"
        min_id = eid
        max_id = eid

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
            sections_latex = generate_section_latex_llm(dataset, query_id,
                                                        query)

            print("generate title...")
            poster_title = llm.generate_poster_title(
                query, sections_latex)["poster_title"]
            latex_code = generate_header_latex(poster_title)

            # 添加第一栏内容 (Introduction, Mechanism)
            latex_code += sections_latex.get("introduction", "")
            latex_code += sections_latex.get("mechanism", "")

            # --- 切换到第二栏 ---
            latex_code += "\\end{column}\n"
            latex_code += "\\separatorcolumn\n"
            latex_code += "\\begin{column}{\\colwidth}\n"

            # 添加第二栏内容 (Application, Challenges, Future Directions, References)
            latex_code += sections_latex.get("application", "")
            latex_code += sections_latex.get("challenges", "")
            print("generate future directions...")
            latex_code += generate_future_directions_latex(
                query, sections_latex)
            print("generate references...")
            references = generate_references_latex(dataset, query_id,
                                                   sections_latex)
            if references:
                latex_code += references

            # 生成 Footer 并结束文档
            latex_code += generate_footer_latex()

            os.makedirs(os.path.dirname(tex_file), exist_ok=True)
            with open(tex_file, 'w', encoding='utf-8') as f:
                f.write(latex_code)


def main():
    """
    Main function to run the poster generation.
    """
    # generate_poster_latex()
    ad_generate_poster_latex()
    # llm_generate_poster_latex()


if __name__ == '__main__':
    main()
