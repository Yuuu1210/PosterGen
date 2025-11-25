"""
完成与豆包的交互
"""
import base64
import json
import mimetypes  # 用于自动判断图片类型

import fitz
from volcenginesdkarkruntime import Ark

import settings
from src.utils import logger_config

logger = logger_config.get_logger(__name__)


def image_to_base64(image_path):
    """
    将图像或 PDF 文件转换为 base64 数据 URL
    """
    # Determine the MIME type of the file
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        # Fallback if MIME type can't be guessed
        image_path_lower = image_path.lower()
        if image_path_lower.endswith(('.jpg', '.jpeg')):
            mime_type = 'image/jpeg'
        elif image_path_lower.endswith('.png'):
            mime_type = 'image/png'
        else:
            raise ValueError(f"Could not determine MIME type for {image_path}")

    with open(image_path, "rb") as file:
        encoded_string = base64.b64encode(file.read()).decode('utf-8')
    return f"data:{mime_type};base64,{encoded_string}"


def pdf_to_base64(pdf_path: str, page_number: int = 0) -> str:
    """
    将 PDF 的指定页面转换为 PNG 图像，然后返回其纯粹的 Base64 编码字符串。

    Args:
        pdf_path: PDF 文件的路径。
        page_number: 要转换的页面索引（从 0 开始）。

    Returns:
        页面图像的纯 Base64 编码字符串。
    """
    try:
        # 1. 打开 PDF 文件
        doc = fitz.open(pdf_path)

        # 2. 选择指定的页面 (确保页码在范围内)
        if page_number >= len(doc):
            raise ValueError(f"页码 {page_number} 超出范围，文档只有 {len(doc)} 页。")
        page = doc.load_page(page_number)

        # 3. 将页面渲染为像素图 (pixmap)。可以调整 dpi 来改变清晰度
        pix = page.get_pixmap(dpi=150)

        # 4. 将像素图转换为 PNG 格式的字节流
        img_bytes = pix.tobytes("png")

        # 5. 关闭文档
        doc.close()

        # 6. 对 PNG 字节流进行 Base64 编码并返回
        encoded_string = base64.b64encode(img_bytes).decode('utf-8')

        # 7. 拼接成完整的 Data URL (这是关键步骤！)
        data_url = f"data:image/png;base64,{encoded_string}"

        return data_url

    except FileNotFoundError:
        print(f"错误: PDF 文件未找到 {pdf_path}")
        raise
    except Exception as e:
        print(f"处理 PDF 时发生错误: {e}")
        raise


class DoubaoVisClient:
    """
    构建豆包聊天模型
    """

    def __init__(self):
        self.client = Ark(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key=settings.ARK_API_KEY,
        )

    def is_image_relevant(self, query: str, image: dict) -> dict:
        """
        判断 image 是否与 query 相关

        image 键包含 title, path, source_type, similarity
        """
        system_prompt = """
            You are a sophisticated AI assistant with advanced multimodal capabilities, specializing in relevance analysis for RAG systems. Your goal is to determine if the image is helpful for visually answering the query.

            Definition of "Relevant":
            - An image is considered relevant (true) if its visual content (including any text, diagrams, or labels within the image) directly answers the query, provides strong visual evidence for the answer, or offers crucial context that is essential for understanding or formulating a correct response.
            - An image is considered irrelevant (false) if it is purely decorative, thematically related but lacks the specific detail needed to answer the query, or its content is too ambiguous to be useful. The image title can provide context, but the final judgment must be based on the visual information in the image itself.

            Instructions:
            1. Analyze the Query: First, fully understand the user's question.
            2. Analyze the Image Content: Carefully examine the visual content of the image. Pay close attention to all objects, labels, text, charts, or any other data present in the image.
            3. Create a Brief Description: Objectively describe the main subjects and actions in the image. This will be your desc.
            4. Evaluate Helpfulness: Synthesize the information from the query, image title, and the visual content. Ask yourself: "Does the visual information in this image directly help me answer the user's query?"
            5. Formulate Your Analysis: Based on your evaluation, write a step-by-step analysis explaining why the image is or is not helpful for answering the query.
            6. Provide a Confidence Score: Rate your confidence in your own conclusion on a scale of 0.0 to 1.0.

            JSON Output Structure:
            You MUST provide your response in a single, valid JSON object. Do not add any text before or after the JSON object. The structure must be as follows:
            {
                "analysis": "A step-by-step reasoning for your decision. Explain how the visual content of the image does or does not help in answering the query.",
                "desc": "A concise, objective description of what is visually present in the image.",
                "relevant": "A boolean value, true or false.",
                "score": "A float number between 0.0 and 1.0, representing your confidence in your own analysis and conclusion."
            }
        """
        user_prompt = f"""
            Query: {query}
            Image Title: {image["title"]}
        """
        encoded_image = image_to_base64(image["path"])

        response = self._generate_response(system_prompt, user_prompt,
                                           encoded_image)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("is_image_relevant response: %s", response)

        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error("JSON decode error: %s", e)
            return {
                "analysis": "Invalid JSON response",
                "desc": "",
                "relevant": False,
                "score": 0.0
            }

    def evaluate_aesthetic_score(self, image_path: str) -> dict:
        """
        评估图像的美学分数
        """
        system_prompt = """
            You are to act as an expert in information design and visual communication, with a specialization in evaluating scientific and technical posters. Your task is to provide an impartial and structured assessment of a poster's aesthetic quality based on a given description or representation.

            You will evaluate the poster across three specific dimensions, assigning a score from 1 (very poor) to 5 (excellent) for each. The dimensions are:

            1.  **Visual Attractiveness**: How visually appealing is the poster? Does it effectively grab the reader's attention and spark interest?
            2.  **Layout & Formatting**: How professional, organized, and aesthetically pleasing is the overall layout and formatting?
            3.  **Informational Clarity**: To what extent does the design enhance the readability and comprehensibility of the information, helping the reader digest the content quickly and easily?

            You MUST provide your final output in a single, valid JSON object, and nothing else. Do not include any text or formatting outside of this JSON structure.

            The JSON object must contain the following keys:
            - "analysis": A string containing a detailed, step-by-step rationale for the scores you have assigned across all three dimensions.
            - "aesthetic_score": A list of three integers. Each integer must be between 1 and 5. The list must correspond to the scores for [Visual Attractiveness, Layout & Formatting, Informational Clarity] in that exact order.
            - "score": A float between 0.0 and 1.0, representing your confidence in your evaluation based on the provided information. 1.0 indicates very high confidence.
        """
        user_prompt = """
            Please evaluate the aesthetic quality of the poster represented by the image.
        """
        encoded_image = pdf_to_base64(image_path)

        response = self._generate_response(system_prompt, user_prompt,
                                           encoded_image)
        # logger.info("evaluate_aesthetic_score response: %s", response)

        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error("JSON decode error: %s", e)
            return {
                "analysis": "Invalid JSON response",
                "aesthetic_score": [0, 0, 0],
                "score": 0.0
            }

    def _generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        encoded_image: str,
        **args,
    ) -> str:
        params = {
            "model": settings.ARK_VISION_ENDPOINT_ID,
            "temperature": 0.3,
            "max_tokens": 1000,
        }
        params.update(args)

        completion = self.client.chat.completions.create(
            messages=[{
                "role": "system",
                "content": system_prompt
            }, {
                "role":
                    "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": encoded_image
                        },
                    },
                ],
            }],
            **params,
        )

        return completion.choices[0].message.content


def main():
    """
    主函数
    """
    pass


if __name__ == "__main__":
    main()
