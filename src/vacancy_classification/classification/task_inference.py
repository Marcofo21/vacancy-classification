"""Tasks for classifying job vacancy texts using LLM inference on GPU."""

import pandas as pd
import pytask
import torch
from pytask import task
from transformers import pipeline

from vacancy_classification.config import BLD, SRC


BENEFITS = [
    "Flexible working hours",
    "Familiar and supportive work environment",
    "Good chances of hiring after apprenticeship",
    "Support for training costs",
    "Varied working environment",
    "Good connection to public transport",
    "Further education",
    "Company events",
    "Training and development",
    "Company-provided devices",
    "Transport support",
    "Housing or relocation assistance",
    "Social responsibility / sustainability",
    "Bonuses or extra pay",
]

REQUIREMENTS = [
    "Soft skills",
    "Interest and enthusiasm",
    "Performance-based",
    "Cognitive and abstract reasoning",
    "Technical understanding",
    "Mittlere Reife",
    "Allgemeine Hochschulreife (Abitur)",
    "Fachgebundene Hochschulreife / Fachabitur",
    "Realschulabschluss",
]


def _create_chatbot(model_name, token, device="cuda", max_new_tokens=256):
    """Initialize the text generation pipeline.

    Args:
        model_name: HuggingFace model identifier.
        token: HuggingFace API token.
        device: Device for inference ('cuda' or 'cpu').
        max_new_tokens: Maximum tokens to generate.

    Returns:
        HuggingFace pipeline for text generation.

    """
    return pipeline(
        "text-generation",
        model=model_name,
        max_new_tokens=max_new_tokens,
        torch_dtype=torch.bfloat16,
        token=token,
        device=device,
    )


def _build_messages(text, user_prompt, system_prompt):
    """Construct chat messages for the LLM.

    Args:
        text: The vacancy text to classify.
        user_prompt: The question to ask about the text.
        system_prompt: System instructions for the model.

    Returns:
        List of message dicts formatted for chat completion.

    """
    full_user_prompt = f"{user_prompt}\n\n{text}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": full_user_prompt},
    ]


def _extract_response(chatbot_output):
    """Extract the assistant response from pipeline output.

    Args:
        chatbot_output: Raw output from the text generation pipeline.

    Returns:
        String content of the assistant's response.

    """
    return chatbot_output[0]["generated_text"][2]["content"]


def classify_text(text, user_prompt, chatbot, system_prompt):
    """Classify a single text using the LLM.

    Args:
        text: Text content to classify.
        user_prompt: Classification question.
        chatbot: Initialized text generation pipeline.
        system_prompt: System instructions for the model.

    Returns:
        Classification response string (typically 'Yes' or 'No').

    """
    messages = _build_messages(text, user_prompt, system_prompt)
    output = chatbot(messages)
    return _extract_response(output)


def code_vacancy_texts(text_data, text_column, feature_name, chatbot, system_prompt):
    """Apply classification to all texts in a DataFrame.

    Args:
        text_data: DataFrame containing vacancy texts.
        text_column: Name of column containing text to classify.
        feature_name: The feature/benefit/requirement to detect.
        chatbot: Initialized text generation pipeline.
        system_prompt: System instructions for the model.

    Returns:
        DataFrame with single column containing classification results.

    """
    user_prompt = f"Tell me whether this job offers {feature_name}."
    coded = pd.DataFrame(index=text_data.index)
    coded[feature_name] = text_data[text_column].apply(
        classify_text,
        args=(user_prompt, chatbot, system_prompt),
    )
    return coded


def code_requirement_texts(text_data, text_column, requirement, chatbot, system_prompt):
    """Apply requirement classification to all texts in a DataFrame.

    Args:
        text_data: DataFrame containing vacancy texts.
        text_column: Name of column containing text to classify.
        requirement: The requirement to detect.
        chatbot: Initialized text generation pipeline.
        system_prompt: System instructions for the model.

    Returns:
        DataFrame with single column containing classification results.

    """
    user_prompt = f"Tell me whether this job requires the worker to have/be {requirement}."
    coded = pd.DataFrame(index=text_data.index)
    coded[requirement] = text_data[text_column].apply(
        classify_text,
        args=(user_prompt, chatbot, system_prompt),
    )
    return coded


MODEL_NAME = "mistralai/Mistral-Small-24B-Instruct-2501"
HF_TOKEN = "Insert-your-HuggingFace-token-here"
SYSTEM_PROMPT = (
    "You are a useful human agent tasked with extracting some features from "
    "text data from job postings. You can only answer Yes or No to the question asked, "
    "and cannot add any other text."
)


for benefit in BENEFITS:

    @task(id=f"Make vacancy codings for: {benefit}")
    @pytask.mark.persist
    def task_make_vacancy_codings(
        text_data_path=SRC / "data" / "vacancies" / "all_texts.arrow",
        benefit_to_code=benefit,
        produces=BLD / "coded_vacancies" / f"vacancy_codings_{benefit}.arrow",
    ):
        """Code vacancy texts for a specific benefit using GPU inference."""
        text_data = pd.read_feather(text_data_path)
        text_data["description_and_benefits"] = (
            text_data["job_description"] + " " + text_data["benefits"]
        )
        chatbot = _create_chatbot(MODEL_NAME, HF_TOKEN)
        coded = code_vacancy_texts(
            text_data,
            text_column="description_and_benefits",
            feature_name=benefit_to_code,
            chatbot=chatbot,
            system_prompt=SYSTEM_PROMPT,
        )
        coded.to_feather(produces)


for requirement in REQUIREMENTS:

    @task(id=f"Make vacancy codings for: {requirement}")
    @pytask.mark.persist
    def task_make_requirements_codings(
        text_data_path=SRC / "data" / "vacancies" / "all_texts.arrow",
        req=requirement,
        produces=BLD / "coded_vacancies" / f"vacancy_codings_{requirement}.arrow",
    ):
        """Code vacancy texts for a specific requirement using GPU inference."""
        text_data = pd.read_feather(text_data_path)
        chatbot = _create_chatbot(MODEL_NAME, HF_TOKEN)
        coded = code_requirement_texts(
            text_data,
            text_column="worker_description",
            requirement=req,
            chatbot=chatbot,
            system_prompt=SYSTEM_PROMPT,
        )
        coded.to_feather(produces)
