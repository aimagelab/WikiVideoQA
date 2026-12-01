"""Exact baseline prompt and legacy parser, without ML imports."""
import json
import re

def create_judge_messages(question, ground_truth, prediction):
    system_prompt = (
        "You are an expert evaluator for a Knowledge-Based Video Question Answering benchmark. "
        "Your task is to compare a Model Prediction against the Ground Truth answer.\n\n"
        "Rules:\n"
        "1. The Ground Truth is often a short phrase, while the Model Prediction might be a full sentence.\n"
        "2. You must evaluate if the Prediction is factually correct and aligns with the Ground Truth.\n"
        "3. Ignore minor grammatical differences, synonyms, or extra context provided in the Prediction, "
        "as long as the core answer matches the Ground Truth.\n"
        "4. Output your evaluation STRICTLY in JSON format with two keys: 'reasoning' (a brief explanation) "
        "and 'match' (boolean true or false)."
    )

    user_prompt = (
        f"Question: {question}\n"
        f"Ground Truth: {ground_truth}\n"
        f"Model Prediction: {prediction}\n\n"
        "Output JSON:"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

def extract_json_from_response(response_text):
    try:
        json_match = re.search(r'\{.*\}', response_text.replace('\n', ''))
        if json_match:
            return json.loads(json_match.group(0))
        return {"reasoning": "Failed to parse JSON", "match": False}
    except json.JSONDecodeError:
        return {"reasoning": "JSON Decode Error", "match": False}
