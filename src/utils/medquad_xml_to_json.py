"""
将 medquad 的原始 xml 转换为 json
"""
import json
import os
import xml.etree.ElementTree as ET


def convert_xml_to_json(root_dir, num_files, output_file):
    """
    将指定目录下的多个XML文件转换为一个JSON文件。

    :param root_dir: 存放XML文件的根目录。
    :param num_files: XML文件的总数。
    :param output_file: 输出的JSON文件名。
    """
    all_qa_pairs = []  # 用于存储所有提取出的问答对

    print(f"开始处理 {num_files} 个 XML 文件...")

    for i in range(1, num_files + 1):
        # 1. 构建文件名，使用 zfill(7) 格式化为 7 位数，不足的前面补零
        # 例如，i=1 时，文件名是 "0000001.xml"
        filename = f"{str(i).zfill(7)}.xml"
        file_path = os.path.join(root_dir, filename)

        if not os.path.exists(file_path):
            print(f"警告：文件 {file_path} 不存在，已跳过。")
            continue

        try:
            # 2. 解析 XML 文件
            tree = ET.parse(file_path)
            root = tree.getroot()

            # 3. 提取所需信息
            # a. 提取 Document 的 id
            doc_id = int(root.get('id'))

            # b. 找到 Question 和 Answer
            # 使用 find() 来查找第一个匹配的元素。
            # QAPair -> Question
            question_element = root.find('.//QAPair/Question')
            # QAPair -> Answer
            answer_element = root.find('.//QAPair/Answer')

            # 确保找到了元素再获取文本，避免程序出错
            if question_element is not None and answer_element is not None:
                query = question_element.text.strip(
                ) if question_element.text else ""
                answer = answer_element.text.strip(
                ) if answer_element.text else ""

                # 4. 将提取的数据存为字典
                qa_dict = {"id": doc_id, "query": query, "ans": answer}

                # 5. 将字典添加到主列表中
                all_qa_pairs.append(qa_dict)
            else:
                print(f"警告：在文件 {filename} 中未找到 Question 或 Answer 标签，已跳过。")

        except ET.ParseError:
            print(f"错误：文件 {file_path} 解析失败，可能不是有效的XML文件，已跳过。")
        except Exception as e:
            print(f"处理文件 {file_path} 时发生未知错误: {e}")

    # 6. 将整个列表写入 JSON 文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            # json.dump() 用于将 Python 对象写入文件
            # indent=4 让JSON文件格式化，更易读
            # ensure_ascii=False 确保中文字符或其他非ASCII字符能正确显示，而不是被转义
            json.dump(all_qa_pairs, f, indent=4, ensure_ascii=False)

        print(f"\n处理完成！")
        print(f"总共提取了 {len(all_qa_pairs)} 个问答对。")
        print(f"结果已保存到文件: {output_file}")

    except IOError as e:
        print(f"错误：无法写入JSON文件 {output_file}。原因: {e}")


def main():
    """
    主程序入口
    """
    root_dir = "./data/dataset/medquad/"
    num_files = 981
    output_file = "./experiments/medquad/jsons/mplus_health_topics_qa.json"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    convert_xml_to_json(root_dir, num_files, output_file)


if __name__ == "__main__":
    main()
