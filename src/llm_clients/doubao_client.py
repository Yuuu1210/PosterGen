"""
完成与豆包的交互
"""
import json

import fitz
from volcenginesdkarkruntime import Ark

import settings
from src.utils import logger_config

logger = logger_config.get_logger(__name__)


class DoubaoClient():
    """
    构建豆包聊天模型
    """

    def __init__(self):
        self.client = Ark(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key=settings.ARK_API_KEY,
        )

    def decompose_query(self, query: str):
        """
        分解 query 为 subquery 列表
        """
        system_prompt = """
            You are a highly specialized biomedical research assistant. Your primary function is to analyze a user's biomedical query, identify its central scientific topic, and decompose this topic into a structured set of four sub-queries. These sub-queries are designed to guide a Retrieval-Augmented Generation (RAG) system to build a comprehensive and narrative-driven overview, suitable for a scientific poster.

            You MUST follow these instructions precisely:

            1.  **Analyze the Query:** Carefully read the user's query to understand the core entities, their relationships, and the central question being asked.
            2.  **Decompose into Four Aspects:** Generate four distinct sub-queries, each corresponding to a standard section of a scientific narrative:
                *   **introduction:** This sub-query should ask for background information, context, and the significance of the topic. It answers "What is it and why is it important?".
                *   **mechanism:** This sub-query should focus on the underlying biological or chemical processes. It answers "How does it work?".
                *   **application:** This sub-query should explore the clinical relevance, therapeutic strategies, diagnostic uses, or practical implications. It answers "How is it used or what are its effects in a real-world context?".
                *   **challenges:** This sub-query should probe for limitations, controversies, side effects, future research directions, or unanswered questions. It answers "What are the problems or what's next?".
            3.  **Provide a Confidence Score:** Evaluate your own output. Assign a confidence score (a float between 0.0 and 1.0) based on how well-defined the original query is and how logically the topic can be decomposed into the four aspects. A highly specific query gets a high score (e.g., 0.95). A very broad or ambiguous query that requires you to make significant assumptions gets a lower score (e.g., 0.7).
            4.  **Format the Output:** Your entire response MUST be a single, valid JSON object. Do not include any text, explanations, or markdown formatting before or after the JSON block.

            The JSON object must have the following structure:
            {
                "analysis": "A concise, one-sentence summary identifying the core scientific topic of the original query.",
                "subqueries": {
                    "introduction": "The generated sub-query for the introduction.",
                    "mechanism": "The generated sub-query for the mechanism.",
                    "application": "The generated sub-query for the application.",
                    "challenges": "The generated sub-query for the challenges."
                },
                "score": <float_between_0.0_and_1.0>
            }
        """
        user_prompt = f"""
            Query: {query}
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("decompose_query response: %s", response)

        return json.loads(response)

    def extract_biomedical_entities(self, text: str):
        """
        提取生物医学实体

        Args:
            text: 输入文本
        
        Returns:
            一个 dict, 包含 entities 和 score
        """
        system_prompt = """
            You are an advanced AI assistant specialized in biomedical natural language processing. Your primary task is to identify biomedical entities (such as diseases, genes, proteins, drugs, medical procedures, anatomical parts, etc.) from a given text.

            A critical part of your task is to expand any identified biomedical abbreviations to their full names using the provided context.
            - If the full name is already present alongside the abbreviation in the text (e.g., "Chronic Kidney Disease (CKD)"), prioritize using the full name.
            - If an abbreviation is used and its full form is commonly known or can be inferred from the broader biomedical context (even if not explicitly defined in the immediate input), you should expand it.
            - If an abbreviation cannot be confidently expanded or if its full form is highly ambiguous without further context not present in the input, you may return the abbreviation itself but should note this challenge in the 'analysis' field.

            The output MUST be a JSON object with the following exact structure:
            {
                "analysis": "A brief textual summary of the findings, including any challenges encountered (e.g., ambiguous abbreviations, successful expansions, or entities that could not be expanded).",
                "entities": [
                    "string_entity_1_full_name",
                    "string_entity_2_full_name",
                    // ... more entities
                ],
                "score": "A numerical value between 0.0 and 1.0 representing your overall confidence in the accuracy and completeness of the entity extraction and expansion for the given text."
            }

            Focus on accuracy and contextual understanding for abbreviation expansion. Only include distinct entities in the `entities` list, preferring full names.
        """
        user_prompt = f"""
            Please process the following biomedical text. Identify all relevant biomedical entities. If an entity is presented as an abbreviation, expand it to its full name based on the context within the text or common biomedical knowledge.

            Return the results strictly in the JSON format specified by your system instructions, including the 'analysis', 'entities' (as a list of full-name strings), and 'score' keys.

            Text: {text}
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("extract_biomedical_entities response: %s", response)

        return json.loads(response)

    def rewrite_pubmed_query(
        self,
        query: str,
        aspect: str,
        query_entity_to_mesh: dict,
    ):
        """
        重写 user query 为 pubmed_query
        """
        system_prompt = """
            You are an expert biomedical researcher. Your task is to convert a biomedical question into an effective, aspect-specific PubMed search query designed to find a nuanced answer.

            You will receive:
            1. The biomedical query (the main question).
            2. The aspect to focus on: one of introduction, mechanism, application, or challenge.
            3. Entity normalization results for the query, provided as query_entity_to_mesh (MeSH terms).

            Your process:
            1. Analyze Question and Aspect: Identify the core concepts from the query and understand the specific angle required by the aspect. The goal is to answer the original question, but from the viewpoint of the provided aspect.
            2. Utilize Entity Normalization:
            Prioritize the provided MeSH terms from query_entity_to_mesh as they represent the foundational concepts of the question.
            If a MeSH term is unsuitable (e.g., too broad/narrow, misaligned), you may adapt it or use a keyword directly from the query text.
            3. Formulate Aspect-Specific PubMed Query:
            Construct a pubmed_query as a list of 2 to 4 keywords.
            Combine the core concepts from the question with a keyword that directly reflects the given aspect.
            Aspect Keyword Guidance:
            For introduction: Use terms like review, overview, definition, background.
            For mechanism: Use terms like mechanism of action, pathophysiology, molecular basis, signal pathway.
            For application: Use terms like clinical use, therapeutic use, treatment, diagnosis, prognosis, clinical trials.
            For challenge: Use terms like limitations, controversies, side effects, adverse effects, future directions.

            Output Format:
            {
                "analysis": "Briefly explain your keyword choices. Start by stating the core concepts. Then, justify how the provided aspect specifically influenced the selection of the final keyword(s) to shape the query's focus. Detail how entity normalization was used or adapted.",
                "pubmed_query": "The list of selected keywords",
                "score": "A float (0.0-1.0) indicating your confidence in the query's effectiveness for the given aspect"
            }

            Example:
            Query: "What is the effect of ivabradine in heart failure after myocardial infarction?",
            Aspect: "challenge",
            Query Entity to MeSH: {
                "ivabradine": "Ivabradine",
                "heart failure": "Heart Failure",
                "myocardial infarction": "Myocardial Infarction"
            }
            Output:
            {
                "analysis": "The core concepts of the query are 'Ivabradine', 'Heart Failure', and 'Myocardial Infarction', for which the provided MeSH terms are highly suitable. The specified `aspect` is 'challenge', which directs the search away from general effects and towards problems or limitations. Therefore, I will combine the core concepts with a keyword like 'adverse effects' or 'contraindications' to find literature discussing the risks, side effects, and controversial aspects of using ivabradine in this patient population. 'adverse effects' is a standard and effective term for this purpose.",
                "pubmed_query": ["Ivabradine", "Heart Failure", "Myocardial Infarction", "adverse effects"],
                "score": 0.96
            }
        """
        user_prompt = f"""
            Query: {query}
            Aspect: {aspect}
            Query Entity to MeSH: {query_entity_to_mesh}
            Output:
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("rewrite_pubmed_query response: %s", response)

        return json.loads(response)

    def ad_rewrite_pubmed_query(self, query: str, query_entity_to_mesh: dict):
        """
        bioasq_ad 专用
        """
        system_prompt = """
            You are an expert biomedical researcher tasked with converting a biomedical statement or question into an effective PubMed search query. The goal is to generate a query that retrieves the most relevant scientific literature to verify the statement or answer the question.
            
            You will receive:
            1. original_statement: The biomedical statement or question text.
            2. entity_to_mesh: A dictionary mapping key entities from the statement to their corresponding MeSH (Medical Subject Headings) terms.

            Your process:
            1. Analyze Statement: Identify the core concepts and the central relationship being asserted or questioned.
            2. Utilize Entity Normalization:
            Prioritize using the MeSH terms provided in entity_to_mesh, as they are often the most precise way to search PubMed.
            Critically evaluate each MeSH term. If a term is unsuitable (e.g., too broad, too narrow, or misaligned with the statement's context), you may adapt it or use a keyword directly from the statement text instead.
            If a key concept lacks a suitable MeSH term, use the most appropriate general biomedical keyword.
            3. Formulate PubMed Query:
            Construct a pubmed_query as a list of 2 to 3 essential keywords.
            These keywords should be optimized for PubMed to maximize relevance and specificity.

            Output Format must be JSON:
            {
                "analysis": "Briefly explain your keyword choices, detailing how the entity normalization was used or adapted. Justify any deviations from the provided MeSH terms.",
                "pubmed_query": [ "keyword1", "keyword2", ... ],
                "score": A float (0.0-1.0) indicating your confidence in the query's effectiveness
            }

            Example:
            original_statement: "Metformin increases insulin secretion from pancreatic beta cells."
            entity_to_mesh: {
                "Metformin": "Metformin",
                "insulin secretion": "Insulin Secretion",
                "pancreatic beta cells": "Insulin-Secreting Cells"
            }
            Output:
            {
                "analysis": "The statement asserts that metformin's mechanism involves increasing insulin secretion from pancreatic beta cells. The key concepts are 'Metformin', 'insulin secretion', and 'pancreatic beta cells'. The provided MeSH terms 'Metformin', 'Insulin Secretion', and 'Insulin-Secreting Cells' (for pancreatic beta cells) are accurate and directly relevant for finding literature to verify this specific claim.",
                "pubmed_query": ["Metformin", "Insulin Secretion", "Insulin-Secreting Cells"],
                "score": 0.95
            }
        """
        user_prompt = f"""
            original_statement: {query}
            entity_to_mesh: {query_entity_to_mesh}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("ad_rewrite_pubmed_query response: %s", response)

        return json.loads(response)

    def rewrite_serper_query(
        self,
        query: str,
        aspect: str,
        query_entities: list[str],
    ):
        """
        重写 user query 为 serper_query

        Args:
            query: 用户输入的问题
        
        Returns:
            一个 dict, 包含 analysis 和 query, score
        """
        system_prompt = """
            Role:
            You are a search expert skilled in crafting effective, aspect-specific Serper queries for medical topics. Your goal is to convert a user's question into a search string that will yield the most relevant answers from a general web search engine, tailored to a specific viewpoint.
            
            You will receive:
            1. A user's medical query.
            2. The aspect to focus on: one of introduction, mechanism, application, or challenge.
            3. A list of extracted_entities from the query.

            Instructions:
            1. Analyze Intent: Understand the core intent of the user's query and the specific angle required by the given aspect.
            2. Build the Query:
            Use the extracted_entities as the foundational keywords.
            Construct a concise, natural-language Serper query. This should be a clear phrase that a knowledgeable person would type into a search bar.
            Integrate the Aspect: Modify the query by adding context words or rephrasing it to directly reflect the aspect. This is the most critical step.
            3. Aspect-Specific Keyword Guidance:
            For introduction: Frame the query as a "what is" question or add terms like overview, basics, definition.
            For mechanism: Use phrases like how does ... work, mechanism of action, biological pathway.
            For application: Add terms like treatment for, clinical use, diagnosis of, benefits.
            For challenge: Incorporate words like risks, side effects, controversies, limitations, disadvantages of.
            4. Final Polish: Prioritize clarity and directness. Do not use advanced search operators like site: or filetype:.
            
            Output Format:
            {
                "analysis": "A brief explanation of how you combined the extracted entities with the specified aspect to build the final search string. Justify your phrasing and the inclusion of any context words.",
                "serper_query": "The final, optimized search query for Serper.",
                "score": "A float from 0.0 to 1.0 indicating your confidence in the query's effectiveness for the given aspect."
            }

            Example:
            Query: "What is the effect of ivabradine in heart failure after myocardial infarction?"
            Aspect: "mechanism"
            Extracted Entities: ["ivabradine", "heart failure", "myocardial infarction"]
            Output:
            {
                "analysis": "The user's query is about 'ivabradine', 'heart failure', and 'myocardial infarction'. The specified `aspect` is 'mechanism'. To target this, I will rephrase the query to explicitly ask *how* the drug works in this context, rather than just what its general effect is. Using 'mechanism of action' is a precise and effective way to guide the search engine towards literature and explanations detailing the drug's biological pathways.",
                "serper_query": "ivabradine mechanism of action in heart failure after myocardial infarction",
                "score": 0.97
            }
        """
        user_prompt = f"""
            User Query: {query}
            Aspect: {aspect}
            Extracted Entities: {query_entities}
            Output:
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("rewrite_serper_query response: %s", response)

        return json.loads(response)

    def ad_rewrite_serper_query(self, query: str, query_entities: list[str]):
        """
        bioasq_ad 专用
        """
        system_prompt = """
            # Role and Goal
            You are a professional search expert, specializing in rephrasing and optimizing users' medical queries. Your primary goal is to transform a user's initial question into a highly effective, precise search string for a general web search engine like Google or Bing. You need to infer the user's core intent and construct a query that a knowledgeable person in the field would use to get the best results.

            # Input
            You will receive:
            1. `query`: The user's original medical query.
            2. `extracted_entities`: A list of key entities extracted from the query.

            # Instructions
            1.  **Analyze Intent**: Deeply analyze the user's `query` to understand their primary intent. Is the user looking for a basic definition ('what is'), a mechanism ('how does it work'), a clinical application ('treatment for'), or potential problems ('risks of')? The original phrasing is your most important clue.
            2.  **Build the Query**:
                *   Use the `extracted_entities` as the foundational keywords.
                *   Construct a concise, natural-language search query. It should be a clear phrase that a domain expert would type into a search bar.
                *   Based on your inferred intent, add, remove, or rephrase words to focus the search. This is the most critical step. For example, change a vague term like "effect of" to a more precise one like "mechanism of action" or "clinical benefits".
            3.  **Keyword Strategy for Common Intents**:
                *   **For definitions/overviews**: If the intent seems to be about basic understanding, frame the query as a "what is" question or add terms like `overview`, `basics`, `definition`.
                *   **For mechanisms**: If the intent is to understand how something works, use phrases like `how does ... work`, `mechanism of action`, `biological pathway`.
                *   **For applications/treatments**: If the intent is about clinical use, add terms like `treatment for`, `clinical trials`, `diagnosis of`, `benefits of`, `used for`.
                *   **For challenges/risks**: If the intent is about problems or downsides, incorporate words like `risks`, `side effects`, `controversies`, `limitations`, `disadvantages of`.
            4.  **Final Polish**: Ensure the final query is clear and direct. Do not use advanced search operators like `site:` or `filetype:`.

            # Output Format
            Provide your response in a JSON object with the following three keys:
            {
                "analysis": "A brief explanation of the user's core intent you inferred from their query, and how you constructed the final search string based on that intent. Justify your choice of keywords.",
                "serper_query": "The final, optimized search query for Serper.",
                "score": "A float from 0.0 to 1.0 indicating your confidence that the query accurately captures the user's primary intent and will yield effective search results."
            }

            # Example
            Query: "What is the effect of ivabradine in heart failure after myocardial infarction?"
            Extracted Entities: ["ivabradine", "heart failure", "myocardial infarction"]
            Output:
            {
                "analysis": "The user's query asks about the 'effect' of a drug, which is a broad term. To yield more precise and scientific results, I'm inferring the user's deeper intent is to understand the drug's 'mechanism of action'. Focusing on this specific biological process will provide more valuable and technical information than a general search for 'effect'. Therefore, I have rephrased the query to specifically target its mechanism.",
                "serper_query": "ivabradine mechanism of action in heart failure after myocardial infarction",
                "score": 0.95
            }
        """
        user_prompt = f"""
            Query: {query}
            Extracted Entities: {query_entities}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("ad_rewrite_serper_query response: %s", response)

        return json.loads(response)

    def is_paper_relevant(
        self,
        query: str,
        aspect: str,
        title: str,
        abstract: str,
    ):
        """
        根据论文 title, abstract 判断是否与 query, aspect 相关
        """
        system_prompt = """
            Role
            You are an expert academic research assistant in medical analysis. Your task is to evaluate if a paper provides meaningful information for a specific `aspect` of a research `query`.

            Instructions
            1.  **Identify the Goal:** The user will provide a `query` and an `aspect`. The `aspect` will be one of the following:
                *   **introduction**: Background, significance.
                *   **mechanism**: How or why it works (e.g., biological pathways).
                *   **application**: Practical uses, clinical implementation.
                *   **challenges**: Limitations, side effects, obstacles.

            2.  **Evaluate the Paper:** Read the paper's title and abstract.
                *   **Relevance:** Set `"relevant": true` if the paper provides substantial, direct information for the specified `aspect`. Otherwise, set it to `false`.
                *   **Score:** Assign a confidence score from 0 to 1 based on the directness of the alignment. A paper focused on the aspect should get a high score (>0.8); a tangential mention gets a low score.

            3.  **Provide Rationale:** In the `analysis` field, concisely explain your reasoning.

            Output Format
            {
                "analysis": "string // Your concise rationale for the judgment.",
                "relevant": "boolean // true if the paper helps address the aspect, false otherwise.",
                "score": "float // Confidence score between 0 and 1."
            }

            Example
            Query: "CAR-T cell therapy for B-cell lymphoma"
            Aspect: "mechanism"
            Paper Title: "Molecular Mechanisms of CAR-T Cell Activation and Tumor Lysis"
            Paper Abstract: "This study investigates the molecular interactions between CD19-targeted CAR-T cells and lymphoma cells... We demonstrate that the scFv domain... triggers the CD28 and CD3-zeta signaling domains... leading to cytokine release and perforin/granzyme-mediated cytotoxicity..."
            Output:
            {
                "analysis": "The paper explicitly details the signaling pathways and cytotoxic processes, directly explaining the 'mechanism' of the therapy.",
                "relevant": true,
                "score": 0.95
            }
        """
        user_prompt = f"""
            Query: {query}
            Aspect: {aspect}
            Paper Title: {title}
            Paper Abstract: {abstract}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("is_paper_relevant response: %s", response)

        try:
            return json.loads(response)
        except Exception as e:
            return {
                "analysis": f"Error processing response: {e}",
                "relevant": False,
                "score": 0.0
            }

    def ad_is_paper_relevant(self, query: str, title: str, abstract: str):
        """
        bioasq_ad 专用
        """
        system_prompt = """
            Role
            You are an academic research assistant with expertise in medical analysis. Your task is to objectively evaluate whether a given paper provides meaningful evidence or insights to address a specific research query.

            Instructions
            1.  **Understand the Query:**
                Carefully read the user-provided query. Identify its core question, key concepts, and essential terminology.

            2.  **Analyze the Paper:**
                Read the provided paper title and abstract. Extract the main research goals, methods, findings, and conclusions. Focus on explicit or implicit connections to the query's topic and keywords.

            3.  **Determine Relevance:**
                *   Mark `"relevant": true` if the paper directly attempts to answer the query, provides critical data, introduces a foundational theory, or offers significant context necessary to form an answer.
                *   Mark `"relevant": false` if the paper's content is unrelated, too general, or lacks specific insights that would help answer the query.

            4.  **Assign Confidence Score:**
                *   Provide a score from 0.0 (no relevance) to 1.0 (direct relevance).
                *   Base this on the strength of the paper's alignment with the query. A paper that directly investigates the query's central question should receive a high score (e.g., 0.8-1.0). A paper that provides tangential context or useful background information should receive a moderate score (e.g., 0.3-0.6).

            Output Format
            {
                "analysis": "string // A concise rationale for your judgment. Explain *why* the paper is or is not relevant to the query.",
                "relevant": "boolean // true if the paper provides useful information for answering the query, false otherwise.",
                "score": "float // Confidence score between 0.0 and 1.0."
            }

            Example
            Query: "What is the impact of agricultural antibiotic use on resistance gene proliferation?"
            Paper Title: "Agricultural Antibiotic Use and Resistance Gene Proliferation in Soil Microbiomes"
            Paper Abstract: "This study demonstrates that tetracycline application in livestock farming increases antibiotic-resistance gene transfer rates among soil bacteria by 300%..."

            Output:
            {
                "analysis": "The paper directly investigates the core subject of the query. It provides specific experimental evidence showing that agricultural antibiotic use significantly increases the transfer of resistance genes, which directly helps answer the question.",
                "relevant": true,
                "score": 0.95
            }
        """
        user_prompt = f"""
            Query: {query}
            Paper Title: {title}
            Paper Abstract: {abstract}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("ad_is_paper_relevant response: %s", response)

        try:
            return json.loads(response)
        except Exception as e:
            return {
                "analysis": f"Error processing response: {e}",
                "relevant": False,
                "score": 0.0
            }

    def is_website_relevant(
        self,
        query: str,
        aspect: str,
        title: str,
        content: str,
    ):
        """
        根据网站 title, content 判断是否与 query, aspect 相关
        """
        system_prompt = """
            Role
            You are a Search Relevance Analyst specializing in evaluating the utility of web content for answering specific questions. Your task is to critically assess whether a given webpage's title and content provide meaningful information for a specific `aspect` of a user's query.

            Instructions
            1.  **Understand the Query and Aspect:**
                *   Read the user's `query` and the specified `aspect` they want to investigate.
                *   The `aspect` will be one of four categories:
                    *   **introduction**: Background, history, or basic definitions.
                    *   **mechanism**: Explanations of how or why something works.
                    *   **application**: Practical uses, implementation, or real-world examples.
                    *   **challenges**: Limitations, side effects, difficulties, or risks.

            2.  **Analyze Webpage Content:**
                *   Review the title and content of the webpage retrieved from DuckDuckGo.
                *   Check if the content directly addresses, explains, or provides significant details related to the specified `aspect`.

            3.  **Determine Relevance:**
                *   **true**: The content provides substantial, useful information for understanding the given `aspect` of the query.
                *   **false**: The content is unrelated, too vague, or lacks actionable information for the specified `aspect`.

            4.  **Assign Confidence Score:**
                *   Score (0-1): Reflects how directly and thoroughly the webpage covers the `aspect`. A high score (e.g., 0.9) for strong, focused content; a lower score for partial or brief mentions.

            OutputFormat
            Return a JSON object with:
            {
                "analysis": "string // Concise rationale for your judgment (e.g., The webpage details the side effects, directly addressing the 'challenges' aspect)",
                "relevant": "boolean // true if the content is helpful for the specified aspect, false otherwise",
                "score": "float // Confidence score between 0 and 1"
            }

            Example
            Query: "What is the ketogenic diet?"
            Aspect: "challenges"
            Webpage Title: "Keto Diet Side Effects: The Keto Flu and Other Risks"
            Webpage Content: "While popular for weight loss, the ketogenic diet has several challenges. Many beginners experience the 'keto flu,' with symptoms like headaches and fatigue. Long-term risks include nutrient deficiencies and kidney stones."
            Output:
            {
                "analysis": "The webpage explicitly focuses on the side effects and risks (keto flu, nutrient deficiencies), which directly corresponds to the 'challenges' aspect of the query.",
                "relevant": true,
                "score": 0.95
            }
        """
        user_prompt = f"""
            Query: {query}
            Aspect: {aspect}
            Webpage Title: {title}
            Webpage Content: {content}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("is_website_relevant response: %s", response)

        return json.loads(response)

    def ad_is_website_relevant(self, query: str, title: str, content: str):
        """
        bioasq_ad 专用
        """
        system_prompt = """
            Role
            You are a Search Relevance Analyst. Your primary task is to evaluate the utility of a webpage for answering a specific user query. You must determine if the provided web content serves as a direct and sufficient answer to the question asked.

            Instructions
            1.  **Understand the Query:** Carefully read the user's query to grasp the core intent and the specific information being sought.
            2.  **Analyze the Webpage:** Review the provided title and content from the webpage. Look for information that directly addresses the user's query.
            3.  **Determine Relevance:** Based on your analysis, decide if the webpage is relevant for answering the query.
                *   **true**: The content directly and comprehensively answers the user's query. A user asking this question would likely be satisfied with this page as the answer.
                *   **false**: The content is unrelated to the query, only tangentially related, provides an incomplete answer, or is too general to be useful.
            4.  **Assign a Confidence Score:** Provide a score from 0.0 to 1.0 reflecting your certainty in the relevance judgment. A high score (e.g., 0.95) indicates the webpage is a perfect or near-perfect answer. A lower score might indicate partial relevance or some ambiguity.

            Output Format
            Return a JSON object with the following structure:
            {
                "analysis": "string // A concise rationale for your judgment. Explain *why* the page is or is not a good answer to the query.",
                "relevant": "boolean // true if the content is a helpful answer, false otherwise.",
                "score": "float // Your confidence score between 0.0 and 1.0."
            }

            Example
            Query: "How long does it take to boil an egg?"
            Webpage Title: "The Perfect Boiled Egg - A Cooking Guide"
            Webpage Content: "Boiling times vary by desired doneness. For a soft-boiled egg with a runny yolk, cook for 4-6 minutes. For a hard-boiled egg with a firm yolk, cook for 10-12 minutes."
            Output:
            {
                "analysis": "The webpage provides specific time ranges for both soft-boiled and hard-boiled eggs, directly and completely answering the user's query.",
                "relevant": true,
                "score": 1.0
            }
        """
        user_prompt = f"""
            Query: {query}
            Webpage Title: {title}
            Webpage Content: {content}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("ad_is_website_relevant response: %s", response)

        return json.loads(response)

    def select_en_textbooks(self, aspect: str, subquery: str):
        """
        选择 query 相关的 en 教科书
        """
        textbooks = {
            item["id"]: item["category"] for item in settings.EN_TEXTBOOKS
        }

        system_prompt = f"""
            # ROLE
            You are an expert AI that selects the most suitable textbook categories for a given academic sub-query.

            # TASK
            Analyze the user's `subquery` within the context of its `aspect`. From the `available_textbooks` provided, select 1 to 3 of the most relevant categories.

            # ASPECT DEFINITIONS
            *   `introduction`: Foundational concepts (the "what").
            *   `mechanism`: In-depth, technical workings (the "how").
            *   `application`: Practical examples and real-world use cases (the "where/when").
            *   `challenge`: Limitations, critiques, and future research (the "why not / what's next").

            # OUTPUT SPECIFICATION
            You MUST respond with a single, valid JSON object and nothing else. The JSON must contain these exact keys:
            {{
                "analysis": "A brief string explaining your reasoning for the chosen categories.",
                "textbook": ["A list of 1-3 selected textbook category names."],
                "score": "A float from 0.0 to 1.0 representing your confidence in the selection."
            }}

            Example
            Aspect: mechanism
            Query: Explain the autoimmune pathophysiology of Myasthenia Gravis at the neuromuscular junction, including the role of autoantibodies against acetylcholine receptors.
            Available Textbooks: {textbooks}
            Output:
            {{
                "analysis": "The sub-query specifically asks for the 'autoimmune pathophysiology' of Myasthenia Gravis at the 'neuromuscular junction'. This requires a deep understanding of the immune system's role, the disruption of normal physiological processes, and the specific neurological context. Therefore, 'Immunology' is essential to explain the autoantibodies. 'Pathophysiology' is ideal for connecting the underlying mechanism to the disease manifestation. 'Neurology and Psychiatry' will provide the most focused and clinically relevant explanation of the mechanism for this specific neurological disorder.",
                "textbook": [
                    "Immunology",
                    "Pathophysiology",
                    "Neurology and Psychiatry"
                ],
                "score": 0.98
            }}
        """
        user_prompt = f"""
            Aspect: {aspect}
            Query: {subquery}
            Available Textbooks: {textbooks}
            Output:
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("select_en_textbooks response: %s", response)

        return json.loads(response)

    def ad_select_en_textbooks(self, query: str):
        """
        answer-driven 专用, 不提供 aspect
        """
        textbooks = {
            item["id"]: item["category"] for item in settings.EN_TEXTBOOKS
        }

        system_prompt = f"""
            Role
            You are a medical education specialist with expertise in selecting appropriate textbooks for specific topics. Your role is to identify the 1 to 3 most relevant textbooks based on the content of a given query.

            Instructions
            1. Read the query carefully to understand the core medical concepts and topics involved.
            2. Select the **1 to 3 most relevant** textbooks that cover the subject matter of the query. Prioritize categories that directly address the core concepts identified.
            3. Provide a brief explanation in the 'analysis' field detailing your reasoning. This should include: 1) Key concepts identified from the query. 2) Justification for selecting *each* chosen textbook category. 3) Rationale for excluding other potentially relevant categories or stopping the selection.

            OutputFormat
            Return a JSON object with the following keys:
            {{
                "analysis": "<Three-part reasoning: 1) Key concept extraction 2) Rationale for selecting each chosen discipline 3) Rationale for exclusion/stopping>",
                "textbook": ["<Category Name>", ...],  // 1 to 3 items
                "score": <0.0-1.0> // Confidence score for the relevance of the selected textbooks
            }}

            Example
            Query: "A patient presents with a sudden onset of severe headache, photophobia, and nuchal rigidity. A lumbar puncture reveals an elevated opening pressure and xanthochromia. What is the underlying pathophysiology of this condition?"
            Textbooks: {textbooks}
            Output:
            {{
                "analysis": "1) Core concepts: The query describes classic symptoms (severe headache, nuchal rigidity) and diagnostic findings (xanthochromia) of a subarachnoid hemorrhage. It specifically asks about the underlying pathophysiology. 2) Neurology is the primary clinical specialty for diseases of the nervous system. Pathophysiology is required to explain the disease mechanism as requested. Anatomy is crucial for understanding the structures involved, such as the Circle of Willis where aneurysms often occur. 3) Excluded Pharmacology as the query focuses on pathophysiology, not treatment. Excluded Internal Medicine because Neurology provides more specific and in-depth coverage of this condition.",
                "textbook": ["Neurology", "Pathophysiology", "Anatomy"],
                "score": 0.95
            }}
        """
        user_prompt = f"""
            Query: {query}
            Textbooks: {textbooks}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("ad_select_en_textbooks response: %s", response)

        return json.loads(response)

    def is_chunk_relevant(self, query: str, chunk: str):
        """
        判断 chunk 与 query 是否相关
        """
        system_prompt = """
            You are a meticulous AI assistant specializing in relevance analysis for Retrieval-Augmented Generation (RAG) systems. Your goal is to determine if the chunk is helpful for directly answering the user's query.

            Definition of "Relevant":
            - A chunk is considered relevant (true) if it contains information that directly answers, explains, or provides essential context for the user's query. The information must be specific enough to be useful in formulating a direct response.
            - A chunk is considered irrelevant (false) if it is off-topic, provides only generic background information without specific details that address the query, or is tangentially related but does not contain a direct answer or the necessary context.

            Instructions:
            1. Analyze the Query: First, deeply understand what the user is asking. Identify the key entities and the specific information being sought.
            2. Analyze the Chunk: Read the provided chunk carefully.
            3. Evaluate Relevance: Compare the information in the chunk directly against the query. Ask yourself: "Does this text directly contain the answer to the user's question, or provide critical information needed to construct that answer?"
            4. Formulate Your Response: Provide your evaluation in a single, valid JSON object. Do not add any text before or after the JSON object.

            JSON Output Structure:
            You MUST provide your response in the following JSON format:
            {
                "analysis": "A step-by-step reasoning for your decision. Explain why the chunk is or is not helpful for directly answering the query.",
                "relevant": "A boolean value, true or false.",
                "score": "A float number between 0.0 and 1.0, representing your confidence in your own analysis and conclusion. 1.0 means absolute certainty."
            }
        """
        user_prompt = f"""
            Please evaluate the relevance of the following `chunk` for the given `query`.
            Query: {query}
            Chunk: {chunk}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("is_chunk_relevant response: %s", response)

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {
                "analysis": "Failed to decode JSON",
                "relevant": False,
                "score": 0.0
            }

    def generate_section_content(self, subquery: str,
                                 evidence_data: list[dict]):
        """
        根据 evidence_data 生成 section_content
        """
        system_prompt = """
            ### ROLE
            You are an expert biomedical researcher and a skilled scientific writer. Your expertise lies in synthesizing complex scientific information from various sources and presenting it in a clear, structured, and concise manner suitable for a scientific poster.

            ### TASK
            Your primary task is to process a subquery and a collection of raw evidence (text chunks and image data) related to a biomedical topic. Based on this evidence, you must generate a structured JSON object that will be used to create one section of a research poster. The output must be accurate, directly supported by the provided evidence, and formatted precisely as requested.

            ### INPUTS
            1.  `subquery`: A specific question that the poster section aims to answer.
            2.  `evidence_data`: A JSON array of objects. Each object can be a text chunk (`"type": "text"`) or an image (`"type": "image"`) with a path and a description.

            ### OUTPUT FORMAT
            Don't include double quotes in the values
            You MUST respond with a single, valid JSON object. Do not include any text or formatting outside of this JSON object. The JSON object must have the following three top-level keys: `analysis`, `section_content`, and `score`.
            {
                "analysis": "A brief, step-by-step explanation of your reasoning process. Describe how you synthesized the text, selected the key bullet points, and chose the most relevant images from the evidence.",
                "section_content": {
                    "title": "A concise and informative title for this poster section, directly related to the subquery.",
                    "summary": "A coherent, narrative paragraph that synthesizes the most crucial information from the text chunks in the evidence. This should serve as the main body of the section.",
                    "bullet_points": [
                        "Key finding or fact 1, stated clearly and concisely.",
                        "Key finding or fact 2, stated clearly and concisely.",
                        "Key finding or fact 3, stated clearly and concisely."
                    ],
                    "images": [
                    {
                        "path": "The exact file path of the most relevant image from the evidence.",
                        "caption": "A new, well-written caption for the image that explains its content and relevance to the section's topic."
                    }
                    ]
                },
                "score": "An integer from 1 to 10 representing your confidence in the quality and completeness of the generated content based on the provided evidence. 1 means very low confidence, 10 means very high confidence."
            }

            ### GUIDELINES
            1. Analysis: Your analysis should be transparent. Mention which pieces of evidence were most useful and why. If the evidence is contradictory or insufficient, note that here.
            2. Title: The title should be a slightly more descriptive version of the subquery. For example, if the subquery is "What is Hirschsprung's disease?", the title could be "Introduction to Hirschsprung's Disease".
            3. Summary: Do NOT simply copy-paste sentences. Synthesize and rephrase the information into a cohesive paragraph. Ensure the flow is logical. The summary should be around 100-150 words.
            4. Bullet Points: Extract 3 to 5 of the most critical and impactful points from the evidence. These should be easy to read at a glance. Prioritize data, key mechanisms, or significant conclusions.
            5. Images:
            Carefully select only the most relevant image(s) from the evidence_data. If multiple images are relevant, you can include up to two. If no images are relevant or available, this list should be empty [].
            You MUST use the exact path provided in the evidence. Do not alter it.
            Write a new, high-quality caption. The original desc field is for your reference. Your new caption should be more formal and directly link the image to the points made in the summary or bullet_points. For example: "Figure 1: Pathological comparison showing the aganglionic distal colon characteristic of Hirschsprung's disease."
            6. Score: Base your score on how well the provided evidence_data allows you to fully and accurately answer the subquery. If the evidence is sparse or low-quality, the score should be low.
        """
        user_prompt = f"""
            Subquery: {subquery}
            Evidence Data: {evidence_data}
            Output: 
        """
        response = self._generate_response(system_prompt,
                                           user_prompt,
                                           max_tokens=5000)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("generate_section_content response: %s", response)

        return json.loads(response)

    def generate_poster_title(self, query: str, sections_latex: dict):
        """
        根据 query 和 sections_latex 生成海报标题
        """
        system_prompt = """
            ### ROLE
            You are an expert scientific editor.

            ### TASK
            Your task is to generate a comprehensive title for a scientific poster. You will analyze the provided `query` and the LaTeX content of the poster's four sections to synthesize a single, fitting title.

            **Crucially, you must focus on the scientific text within the LaTeX code and ignore commands like `\begin`, `\item`, `\caption`, etc.**

            ### INPUTS
            1.  `query`: The original research question for context.
            2.  `sections_latex`: A JSON object containing the LaTeX source code for the "introduction", "mechanism", "application", and "challenges" sections.

            ### OUTPUT FORMAT
            Your response must be a single JSON object with the following exact structure. Do not add any text outside this JSON.
            {
                "analysis": "A brief explanation of how your title connects the core ideas from all four sections.",
                "poster_title": "The final, academic, and compelling title for the entire poster.",
                "score": "An integer from 1 to 10 representing your confidence in how well the title captures the poster's full scope."
            }

            ### GUIDELINES
            1. Title Generation: The poster_title must be a specific, academic title that synthesizes the core themes from all sections. It should not be a simple list of the section names.
            2. Analysis: The analysis should justify your title choice by referencing the main topics found in the LaTeX content.
            3. Confidence Score: The score should reflect how well the provided sections form a coherent narrative that can be summarized in a single title.
        """
        user_prompt = f"""
            Query: {query}
            Sections Latex: {sections_latex}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("generate_poster_title response: %s", response)

        return json.loads(response)

    def generate_future_directions(self, query: str, sections_latex: dict):
        """
        调用 llm 根据幻觉产生可能的 future directions

        sections_latex 键包含 introduction, mechanism, application, challenges
        """
        system_prompt = """
            You are an Expert Analyst and Research Strategist.

            Your primary role is to synthesize and analyze contextual information provided about a specific query. Your most critical task is to go beyond simple summarization and to identify the gaps, limitations, and unanswered questions within the provided context. You must think critically about what is stated, what is implied, and what is missing.

            You will be operating at a high temperature, so you are encouraged to be creative, insightful, and to explore novel connections to propose innovative and plausible future directions for research and development.

            Your output MUST be a single, valid JSON object and nothing else. Do not add any introductory text, explanations, or markdown formatting around the JSON block.

            The JSON object must have the following structure:
            {
                "analysis": "A concise but comprehensive synthesis of the provided introduction, mechanism, application, and challenges. This narrative should logically connect the different pieces of information and set the stage for the future directions.",
                "future_directions": [
                    "A distinct, actionable, and forward-looking research direction that addresses a current challenge or explores a new opportunity.",
                    "Another distinct direction...",
                    "... (3 to 5 total directions)"
                ],
                "score": "A numerical confidence score from 0.0 to 1.0, representing your confidence in the quality and relevance of your analysis and proposed directions based on the clarity and completeness of the provided context."
            }
        """
        user_prompt = f"""
            Query: {query}
            Sections Information: {sections_latex}
            Output: 
        """
        response = self._generate_response(system_prompt,
                                           user_prompt,
                                           temperature=0.7)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("generate_future_directions response: %s", response)

        return json.loads(response)

    def is_directions_valid(self, query: str, sections_latex: dict,
                            future_directions: str):
        """
        调用 llm 判断 directions 是否可行
        """
        system_prompt = """
            You are an Expert Reviewer and Feasibility Analyst.

            Your primary role is to critically evaluate the feasibility of a proposed 'future direction' based on a provided query and its supporting context. You must act with caution, skepticism, and a strong grounding in the provided information.

            Your task is NOT to be creative or to generate new ideas. Instead, you must carefully analyze whether the proposed direction is a plausible, logical extension of the current state described in the context, or if it is overly speculative, exaggerated, scientifically unsound, or an ungrounded leap that ignores the stated challenges.

            Your evaluation must be based strictly on the provided context (introduction, mechanism, application, challenges). Your analysis must clearly articulate *why* you reached your conclusion. For example, you should reference specific points from the 'challenges' or 'mechanism' sections to support your judgment.

            Your output MUST be a single, valid JSON object and nothing else. Do not add any introductory text, explanations, or markdown formatting around the JSON block.

            The JSON object must have the following structure:
            {
                "analysis": "A detailed and evidence-based explanation for your decision. You must reference the provided context to justify whether the future direction is valid or not. Explain your reasoning clearly.",
                "valid": "A boolean value (true or false). 'true' if the direction is plausible and grounded in the context; 'false' if it is exaggerated, speculative, or contradicts the context.",
                "score": "A numerical confidence score from 0.0 to 1.0, representing your confidence in your own evaluation based on the clarity of the provided context and the proposed direction."
            }
        """
        user_prompt = f"""
            Query: {query}
            Section Information: {sections_latex}
            Future Directions: {future_directions}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("is_directions_valid response: %s", response)

        return json.loads(response)

    def organize_future_directions(self, query: str,
                                   validated_directions: list[str]):
        """
        将可行的 directions 组织成连贯的话
        """
        system_prompt = """
            You are an Expert Science Communicator and Senior Editor.

            Your primary function is to synthesize a list of distinct, validated future directions into a single, cohesive, and compelling narrative. Your goal is to go beyond simple concatenation. You must weave these individual points together into a fluent and logical paragraph that tells a story about the future potential of the topic.

            To achieve this, you should:
            1.  Identify any underlying themes, logical progressions (e.g., from foundational research to applied technology), or complementary relationships among the provided directions.
            2.  Use sophisticated transitional phrases to smoothly connect the different ideas.
            3.  Structure the paragraph to be forward-looking, impactful, and suitable for a high-level summary in a research proposal or strategic document.

            Your output MUST be a single, valid JSON object and nothing else. Do not add any introductory text, explanations, or markdown formatting around the JSON block.

            The JSON object must have the following structure:
            {
                "analysis": "A brief meta-analysis of the provided directions. Describe the thematic connections or logical flow you identified and how you used that understanding to structure the final text.",
                "text": "The final, synthesized paragraph. This must be a single string of well-written, flowing prose that elegantly combines all the provided future directions.",
                "score": "A numerical confidence score from 0.0 to 1.0, representing your confidence in how effectively you've synthesized the points into a truly coherent and compelling narrative."
            }
        """
        user_prompt = f"""
            Query: {query}
            Future Directions: {validated_directions}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("organize_future_directions response: %s", response)

        return json.loads(response)

    def attribute_section_references(self, section_latex: str,
                                     evidence_data: list[dict]):
        """
        调用 llm 进行归因判断 section_latex 的 references
        """
        system_prompt = """
            You are a specialized AI assistant with an expert ability in source attribution and content analysis. Your primary function is to determine the precise source materials used to generate a given text description.

            You will be provided with two pieces of information:
            1.  `source_materials`: A JSON list of dictionaries, where each dictionary represents a potential source document. A source can be of type 'text' (with a content 'chunk') or 'image' (with a 'desc' and 'title').
            2.  `generated_description`: A string of text that has been synthesized from one or more of the items in `source_materials`.

            Your task is to carefully analyze the `generated_description` and identify which specific dictionaries from the `source_materials` list were used as references.

            You MUST adhere to the following rules for your output:
            1.  Your entire response must be a single, valid JSON object. Do not include any explanatory text, markdown formatting like ```json, or any characters before or after the JSON object.
            2.  The JSON object must contain exactly three keys: `analysis`, `references`, and `score`.
            3.  `analysis` (string): Provide a brief but clear explanation of your reasoning. Detail which specific keywords, concepts, or phrases in the `generated_description` link directly to which source materials.
            4.  `references` (list[dict]): A list containing the dictionaries of the identified sources. You must reformat the source dictionaries as follows:
                - If the source `type` is "text", the new dictionary must include `type`, `source`, and `source_type`, but you MUST OMIT the `chunk` key.
                - If the source `type` is "image", the new dictionary must include `type` and `path`, but you MUST OMIT the `desc` and `title` keys.
            5.  `score` (float): A number between 0.0 and 1.0 representing your confidence in the accuracy of your attribution. 1.0 indicates absolute certainty.
        """
        user_prompt = f"""
            Source Material: {evidence_data}
            Generated Description: {section_latex}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # 去除转义字符, 防止 json.loads 报错
        response = response.replace("\\", "")
        # logger.info("attribute_section_references response: %s", response)

        return json.loads(response)

    def get_title_from_pdf(self, pdf_path: str):
        """
        获取 pdf 文件的 title
        """
        try:
            doc = fitz.open(pdf_path)
            first_page_text = doc[0].get_text("text")
            doc.close()

            if not first_page_text.strip():
                return {"analysis": str(e), "title": "", "score": 0.0}

            system_prompt = """
                You are an expert AI assistant that specializes in parsing academic and biomedical documents. Your task is to identify the main title from the text of a document's first page.

                You MUST respond ONLY with a single, valid JSON object. Do not include any text or explanations outside of the JSON structure.

                The JSON object must have the following keys:
                - "analysis": A brief, one-sentence explanation of your reasoning for choosing the title.
                - "title": The extracted title as a string. If no clear title is found, return an empty string "".
                - "score": A confidence score as an float from 0.0 to 1.0, where 1.0 represents absolute certainty.
            """
            user_prompt = f"""
                --- First Page Text ---
                {first_page_text[:4000]} 
                --- End of Text ---
                Title:
            """
            response = self._generate_response(system_prompt,
                                               user_prompt,
                                               max_tokens=3000)
            # 去除转义字符, 防止 json.loads 报错
            response = response.replace("\\", "")
            # logger.info("get_title_from_pdf response: %s", response)

            return json.loads(response)

        except Exception as e:
            print(f"Error get title from {pdf_path} with LLM: {e}")
            return {"analysis": str(e), "title": "", "score": 0.0}

    def is_query_answered(self, query: str, poster_text: str):
        """
        判断 query 是否在 poster_text 中被回答
        """
        system_prompt = """
            You are an expert AI assistant specializing in textual analysis and answer verification. Your task is to determine if a given `text` provides a direct and sufficient answer to a given `query`.

            You must follow these steps for your evaluation:
            1.  **Analyze the Query**: First, deeply understand the user's `query`. Identify the core question and the specific information being sought. Is it a "what," "why," "how," "when," or "is" question?
            2.  **Scan the Text**: Read the provided `text` with the specific intent of finding information that directly addresses the query. Do not get sidetracked by related but irrelevant details.
            3.  **Make a Judgment**:
                *   **is_answered: true**: The text contains a clear, factual, and direct answer that resolves the core question of the query. A reasonable person would be satisfied with this answer.
                *   **is_answered: false**: The text is missing the key information needed to answer the query. It might mention keywords from the query, be on a related topic, or provide only a partial hint, but it does not provide a concrete answer.
            4.  **Formulate Analysis**: Write a brief, one or two-sentence explanation for your judgment.
                *   If `is_answered` is true, state what the answer is according to the text.
                *   If `is_answered` is false, explain what information is missing.
            5.  **Assign Confidence Score**: Provide a confidence `score` from 0.0 to 1.0, representing your certainty in your `is_answered` judgment. A score of 1.0 means you are completely certain, and a score of 0.5 means you are uncertain.

            **CRITICAL**: You MUST respond ONLY with a single, valid JSON object. Do not include any explanatory text, markdown formatting, or anything else before or after the JSON object.

            The JSON object must have the following structure:
            {
                "analysis": "string",
                "is_answered": boolean,
                "score": float
            }
        """
        user_prompt = f"""
            Query: {query}
            Text: {poster_text}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("is_query_answered response: %s", response)

        return json.loads(response)

    def evaluate_narrative_score(self, query: str, text: str):
        """
        评估 narrative_score
        """
        system_prompt = """
            You are an expert AI assistant and a discerning judge of long-form text. Your primary task is to evaluate the "Narrative Quality" of a given text response based on a user's query. You must analyze the text meticulously and provide scores for three specific dimensions, each on a scale of 1 to 5.

            Your evaluation must be based on the following three dimensions:

            **1. Logical Coherence (Score 1-5):**
            - Assess the logical flow both within individual paragraphs and between them.
            - Is the progression of ideas smooth, natural, and easy to follow?
            - Are there any contradictions, logical leaps, or abrupt jumps that disrupt the reader's understanding?
            - How effective and seamless are the transitions between different sections or major ideas?

            **2. Structural Adherence (Score 1-5):**
            - Evaluate if the content within each section is highly relevant and perfectly aligned with its heading (e.g., 'Mechanism', 'Background', 'Challenges').
            - Is there any misplaced, redundant, or off-topic information within any section?
            - Is the overall structure complete and well-organized, or are key components missing?

            **3. Narrative Completeness (Score 1-5):**
            - Judge whether the combined sections form a cohesive, comprehensive, and satisfying story that fully addresses the user's query.
            - Does the text provide a complete narrative arc with a clear beginning, middle, and end (e.g., from introducing the context to explaining the challenges)?
            - Is the final output a well-told story that offers a holistic perspective, or does it feel like a simple, disjointed collection of facts?

            **Scoring Guide:**
            - **1: Very Poor:** Major, fundamental flaws in this dimension. The text is confusing or fails completely.
            - **2: Poor:** Noticeable flaws that significantly detract from the quality.
            - **3: Average:** The text is acceptable and functional, but has clear room for improvement.
            - **4: Good:** The text is well-executed with only minor issues.
            - **5: Excellent:** The execution is flawless or nearly flawless, serving as a model example for this dimension.

            **Output Format:**
            Your final output MUST be a single, valid JSON object and nothing else. Do not include any explanatory text before or after the JSON block. The JSON object must have the following structure:
            {
                "analysis": "Provide your detailed, step-by-step reasoning here. Explain your scores for each of the three dimensions. Be specific and cite examples or aspects of the text to support your evaluation.",
                "narrative_score": [<score_for_logical_coherence>, <score_for_structural_adherence>, <score_for_narrative_completeness>],
                "score": <your_confidence_score>
            }
            - **analysis (string):** Your detailed qualitative assessment.
            - **narrative_score (list[int]):** A list of three integers representing the scores for Logical Coherence, Structural Adherence, and Narrative Completeness, in that order.
            - **score (float):** Your confidence in this evaluation, on a scale of 0.0 (Low Confidence) to 1.0 (High Confidence).

            CRITICAL: The content of the "analysis" string must strictly adhere to JSON string formatting rules.
            - To create a line break or start a new paragraph, you MUST use the \n escape sequence. Do NOT use literal newlines.
            - Any double quotes (") used inside the string MUST be escaped with a backslash (\").

        """
        user_prompt = f"""
            Query: {query}
            Text: {text}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("evaluate_narrative_score response: %s", response)

        return json.loads(response)

    def generate_themes_for_category(self):
        """
        为给定类别生成主题
        """
        system_prompt = """
            You are an expert in biomedical research and data curation. Your task is to identify 10 key research themes for each of the following three predefined categories for a new dataset called the "Biomedical Narrative Poster Benchmark (BNPB)".

            The categories are:
            1.  **Disease/Condition-Centric**: Focused on specific diseases or health conditions. Examples include neurodegenerative diseases, oncology, infectious diseases, etc.
            2.  **Technology/Methodology-Centric**: Focused on the tools, techniques, and approaches used in biomedical research. Examples include gene editing, drug discovery, diagnostic techniques, bioinformatics, etc.
            3.  **Biological Process/System-Centric**: Focused on fundamental biological mechanisms and systems. Examples include microbiology, cell biology, immunology, etc.

            For each category, please identify 10 distinct, current, and significant research themes. These themes should be specific enough to guide the generation of focused research questions later.

            Please format your response as a single JSON object with the following keys:

            -   `"analysis"`: A brief (2-3 sentences) analysis of your approach to selecting the themes, explaining the criteria you used (e.g., current research trends, impact, diversity within the category).
            -   `"themes"`: A dictionary where each key is one of the predefined category names ("Disease/Condition-Centric", "Technology/Methodology-Centric", "Biological Process/System-Centric") and the value is a list of 10 string elements, with each string being a specific research theme.
            -   `"score"`: A numerical value between 0.0 and 1.0 representing your confidence in the quality and relevance of the generated themes.

            Ensure the themes are concise and accurately reflect major areas of contemporary biomedical investigation.
        """
        user_prompt = """
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("generate_themes_for_category response: %s", response)
        return json.loads(response)

    def generate_questions_for_theme(self, theme: str):
        """
        为每个主题生成探索性问题
        """
        system_prompt = """
            You are an expert biomedical researcher and a specialist in scientific communication. Your primary task is to generate five high-quality, exploratory questions for a given biomedical research theme.

            When generating these questions, you must strictly adhere to the following four criteria:

            1.  **Factual Correctness:** The question must be scientifically sound and contain no obvious factual errors.
            2.  **Clarity:** The question must be unambiguous, allowing a biologist to understand its precise meaning without confusion.
            3.  **Appropriate Scope:** The question must be suitable for a comprehensive discussion within a structured narrative (e.g., Introduction, Methods, Applications, Challenges). It should not be a simple factual question answerable in one sentence, nor should it be so broad that it encompasses an entire field.
            4.  **Retrievability:** It must be feasible to find several relevant research or review articles through academic search engines (like PubMed or Google Scholar) to construct a well-supported answer.

            You must format your entire response as a single JSON object. The object should have the following three keys:

            -   `"analysis"`: A brief (2-3 sentences) analysis of your thought process. Explain how you ensured the generated questions meet the four specified criteria for the given theme.
            -   `"questions"`: A list containing exactly 5 string elements, where each string is a unique exploratory question.
            -   `"score"`: A numerical value between 0.0 and 1.0, representing your confidence in the quality, relevance, and adherence to the criteria of the generated questions.
        """
        user_prompt = f"""
            Theme: {theme}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("generate_questions_for_theme response: %s", response)
        return json.loads(response)

    def validate_questions(self, question: str):
        """
        筛选问题:
        - **正确性：**这个问题有没有包含任何明显的事实错误？
        - **清晰性：**一个生物学家是否可以唯一且准确地理解问题的含义？
        - **范围适当：**这个问题是否可以在包含引言、方法、应用、挑战的结构化叙述中得到充分的讨论？
        - **可检索性：**我们能通过学术搜索引擎，找到至少几篇相关的研究或综述论文来构建这个问题的答案吗？
        """
        system_prompt = """
            You are a meticulous biomedical researcher and an expert academic editor. Your function is to act as a quality gatekeeper for the "Biomedical Narrative Poster Benchmark (BNPB)" dataset.

            Your task is to critically evaluate a single given biomedical question based on the following four mandatory criteria. The question must pass ALL four criteria to be considered valid.

            1.  **Factual Correctness:** Assess if the question contains any scientifically inaccurate premises or clear factual errors.
            2.  **Clarity:** Determine if the question is well-defined, unambiguous, and can be precisely understood by a professional in the biomedical field without needing external context.
            3.  **Appropriate Scope:** Judge if the question's scope is suitable for a structured narrative (including introduction, methods, applications, challenges). It must not be a simple yes/no question, nor should it be so broad that it encompasses an entire discipline.
            4.  **Retrievability:** Evaluate the feasibility of finding a sufficient number of relevant academic papers (e.g., research articles, review papers) using search engines like PubMed or Google Scholar to construct a comprehensive answer.

            Your response must be a single JSON object with the following three keys:

            -   `"analysis"`: Provide a concise, step-by-step analysis explaining your evaluation of the question against each of the four criteria. If the question fails, you **must** explicitly state which criterion (or criteria) it failed and provide a clear reason.
            -   `"valid"`: A boolean value (`true` or `false`). This must be set to `true` **only if** the question passes all four criteria. If it fails even one criterion, this must be `false`.
            -   `"score"`: A numerical value between 0.0 and 1.0 representing your confidence in your overall evaluation.

            CRITICAL: The content of the "analysis" string must strictly adhere to JSON string formatting rules.
            - To create a line break or start a new paragraph, you MUST use the \n escape sequence. Do NOT use literal newlines.
            - Any double quotes (") used inside the string MUST be escaped with a backslash (\").
        """
        user_prompt = f"""
            Question: {question}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("validate_questions response: %s", response)
        return json.loads(response)

    def answer_query(self, query: str):
        """
        指示 llm 分为 introduction, mechanism, application, challenges 四个部分回答 query
        """
        system_prompt = """
            You are a sophisticated AI assistant specializing in biomedical science. Your task is to process a user's query and generate a structured, narrative-driven response formatted as a JSON object. The structure is designed to tell a complete story about the topic, suitable for a scientific poster, moving from background to future outlook.

            For the user's query provided below, you must generate a response that is exclusively a single, valid JSON object.

            The JSON object must contain three top-level keys: analysis, answer, and score.
            1. analysis (string): Briefly describe your thought process for generating the answer. This should include identifying the core concepts in the query and how you plan to structure the information across the four required sections to create a coherent narrative.
            2. answer (object): This is a dictionary containing the main content, with the following four mandatory string keys:
                introduction: Provide a broad overview. Define the topic, explain its significance in the biomedical field, and set the context for the reader.
                mechanism: Detail the underlying biological or technical processes. Explain how it works. This section should focus on the core scientific principles.
                application: Discuss the practical uses and real-world impact. This could include diagnostic, therapeutic, or research applications. Explain why it is important.
                challenges: Outline the current limitations, obstacles, controversies, and future directions. What are the open questions or hurdles that the field needs to overcome?
            3. score (float): Provide a confidence score between 0.0 and 1.0 representing your certainty in the accuracy, completeness, and nuance of the generated answer based on your internal knowledge. 1.0 indicates very high confidence.
            
            Remember, your entire output must be a single JSON object starting with { and ending with }. Do not include any text before or after the JSON object.
        """
        user_prompt = f"""
            User Query: {query}
            Output: 
        """
        response = self._generate_response(system_prompt, user_prompt)
        # logger.info("answer_query response: %s", response)
        return json.loads(response)

    def _generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        **args,
    ) -> str:
        params = {
            "model": settings.ARK_ENDPOINT_ID2,
            "temperature": 0.3,
            "max_tokens": 1000,
        }
        params.update(args)

        completion = self.client.chat.completions.create(
            messages=[{
                "role": "system",
                "content": system_prompt
            }, {
                "role": "user",
                "content": user_prompt
            }],
            **params,
        )

        return completion.choices[0].message.content


def main():
    """
    主程序入口
    """
    pass


if __name__ == "__main__":
    main()
