"""Original rationale+match judge, thinking off, strict JSON and audited fallback."""
import ast
import hashlib
import inspect
import json

PROTOCOL = 'nothinking4096_reasoning_match_false_fallback_v1'


def messages(create, question, reference, prediction):
    result = create(question, reference, prediction)
    # Keep original instructions including brief rationale before the verdict.
    result[0]['content'] += (
        '\nFormatting requirements: Return exactly one complete JSON object with exactly '
        'these two keys, in this order: "reasoning" (a string containing the brief explanation), '
        'then "match" (the JSON boolean true or false, not a quoted string). '
        'Use double quotes for keys and string values. Escape any double quotes, backslashes, '
        'or newlines inside the explanation according to JSON syntax. '
        'Do not include markdown fences, extra keys, or text before or after the JSON object.')
    return result


def prompt_hash():
    return hashlib.sha256(ast.dump(ast.parse(inspect.getsource(messages)).body[0]).encode()).hexdigest()


def validate(c):
    if (c.get('evaluation_protocol') != PROTOCOL or c['sampling']['max_tokens'] != 4096
            or c['judge']['thinking'] is not False or c.get('invalid_judge_policy') != 'false_with_audit'
            or c['judge'].get('prompt_function_sha256') != prompt_hash()):
        raise ValueError('Non-thinking4096 protocol configuration mismatch')


def repeatability_waived(c):
    validate(c)
    w = c.get('repeatability_waiver', {})
    if (w.get('authorized_by') != 'user' or
            w.get('instruction') != 'launch all models and human agreement directly; no new repeatability tests'):
        raise ValueError('Direct launch requires the recorded user waiver')
    return True


def parse(text, finish_reason, protocol=PROTOCOL):
    if protocol != PROTOCOL: raise ValueError('Wrong non-thinking protocol')
    if finish_reason not in ('stop', 'length'):
        raise ValueError('Technical judge failure must not become a false verdict')
    error = None; payload = None
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('duplicate key')
            result[key] = value
        return result
    try:
        payload = json.loads(text.strip(), object_pairs_hook=unique)
        if (not isinstance(payload, dict) or set(payload) != {'reasoning', 'match'}
                or not isinstance(payload['reasoning'], str) or type(payload['match']) is not bool):
            error = 'invalid_schema'
    except (ValueError, TypeError):
        error = 'invalid_json'
    if finish_reason == 'length': error = 'truncated'
    valid = error is None
    return dict(correct=payload['match'] if valid else False, judge_parse_valid=valid,
        judge_evaluation=payload, judge_final_output=text.strip(), judge_thinking=None,
        judge_protocol=protocol, fallback_applied=not valid, fallback_reason=error,
        decision_source='judge' if valid else 'invalid_format_false_fallback')
