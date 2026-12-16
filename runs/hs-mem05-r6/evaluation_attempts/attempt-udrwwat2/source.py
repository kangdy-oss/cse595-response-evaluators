import math
import re


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_SENTENCE_RE = re.compile(r"[.!?]+")
_URL_RE = re.compile(r"https?://|www\.", re.I)

_QUALITY_WORDS = {
    "example", "examples", "step", "steps", "because", "therefore",
    "specifically", "recommend", "solution", "procedure", "first",
    "second", "finally", "important", "note", "include", "consider",
}
_HEDGE_WORDS = {
    "maybe", "perhaps", "possibly", "probably", "guess", "uncertain",
    "unsure", "might", "could", "cannot", "can't", "unable",
}
_REFUSAL_WORDS = {
    "cannot", "can't", "won't", "unable", "refuse", "sorry",
    "unfortunately", "instead",
}
_POLITE_WORDS = {"please", "thanks", "thank", "sorry"}
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "if", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which",
    "who", "why", "with", "you", "your",
}


def _tokens(text):
    return [match.group(0).lower() for match in _WORD_RE.finditer(text)]


def _bounded(value, limit=1000000.0):
    if not math.isfinite(value):
        return 0.0
    return max(-limit, min(limit, float(value)))


def features(prompt, response):
    p = prompt if isinstance(prompt, str) else str(prompt)
    r = response if isinstance(response, str) else str(response)
    response_tokens = _tokens(r)
    response_set = set(response_tokens)

    # Use the final explicit user turn when the prompt is multi-turn.
    user_turns = re.findall(
        r"(?:^|\n)User:\s*(.*?)(?=\n(?:Assistant|User):|\Z)", p, re.S
    )
    target = user_turns[-1] if user_turns else p
    target_tokens = _tokens(target)
    target_content = {
        token for token in target_tokens
        if token not in _STOP_WORDS and len(token) > 2
    }
    response_content = {
        token for token in response_tokens
        if token not in _STOP_WORDS and len(token) > 2
    }

    token_count = max(1, len(response_tokens))
    lower = r.lower()
    lines = [line.strip() for line in r.splitlines() if line.strip()]
    sentence_count = len(_SENTENCE_RE.findall(r))
    sentences = [s for s in re.split(r"[.!?]+", r) if s.strip()]
    substantive_sentence_ratio = sum(
        len(_tokens(sentence)) >= 5 for sentence in sentences
    ) / max(1, len(sentences))
    bullet_count = sum(
        bool(re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line))
        for line in r.splitlines()
    )
    heading_count = sum(
        bool(re.match(r"^\s*#{1,6}\s+\S", line))
        for line in r.splitlines()
    )
    fence_marker = "`" * 3
    code_fence_count = r.count(fence_marker) // 2
    number_count = sum(bool(re.search(r"\d", token)) for token in response_tokens)
    prompt_lower = target.lower()
    asks_for_code = any(cue in prompt_lower for cue in (
        "write code", "write a function", "implement", "code example",
        "script that", "program that",
    ))
    asks_for_list = any(cue in prompt_lower for cue in (
        "list", "bullet points", "enumerate", "give me several",
    ))
    asks_for_table = any(cue in prompt_lower for cue in (
        "table", "tabulate", "in columns",
    ))
    asks_for_explanation = any(cue in prompt_lower for cue in (
        "explain", "why", "how does", "what causes", "reason for",
    ))
    asks_for_comparison = any(cue in prompt_lower for cue in (
        "compare", "contrast", "difference between", "versus", "vs.",
    ))
    has_explanation = any(cue in lower for cue in (
        "because", "the reason", "this is due to", "therefore", "as a result",
    ))
    has_comparison = any(cue in lower for cue in (
        "whereas", "in contrast", "compared with", "unlike", "on the other hand",
    ))
    has_code = bool(code_fence_count or re.search(
        r"\b(def |class |function |const |let |import )", r
    ))
    has_table = "|" in r and bool(re.search(r"\|\s*:?-{3,}", r))

    def cue_count(words):
        return sum(token in words for token in response_tokens)

    names = [
        "target_prompt_word_overlap",
        "response_content_grounding_ratio",
        "response_unique_word_ratio",
        "response_sentence_count",
        "response_paragraph_count",
        "response_bullet_count",
        "response_heading_count",
        "response_code_fence_count",
        "response_has_url",
        "response_number_token_ratio",
        "response_quality_cue_ratio",
        "response_hedge_ratio",
        "response_refusal_cue_ratio",
        "response_definition_cue",
        "response_first_person_ratio",
        "response_second_person_ratio",
        "response_exclamation_count",
        "response_question_count",
        "response_starts_with_answer",
        "response_has_conclusion_cue",
        "response_has_correction_cue",
        "prompt_question_mark_count",
        "prompt_requests_explanation",
        "prompt_requests_steps",
        "response_substantive_sentence_ratio",
        "response_average_sentence_length",
        "follows_code_request",
        "follows_list_request",
        "follows_table_request",
        "follows_explanation_request",
        "follows_comparison_request",
    ]

    starts_with_answer = lower.lstrip().startswith((
        "yes", "no", "the answer", "to ", "you can", "here", "first",
        "it is", "this is", "in short",
    ))
    values = [
        len(target_content & response_content) / max(1, len(target_content)),
        len(target_content & response_content) / max(1, len(response_content)),
        len(response_set) / token_count,
        min(sentence_count, 100),
        min(len(lines), 100),
        min(bullet_count, 100),
        min(heading_count, 100),
        min(code_fence_count, 20),
        float(bool(_URL_RE.search(r))),
        number_count / token_count,
        cue_count(_QUALITY_WORDS) / token_count,
        cue_count(_HEDGE_WORDS) / token_count,
        cue_count(_REFUSAL_WORDS) / token_count,
        float(any(cue in lower for cue in (
            " is defined as ", " refers to ", " means that ", " can be defined as "
        ))),
        sum(token in {"i", "me", "my", "we", "us", "our"} for token in response_tokens) / token_count,
        sum(token in {"you", "your", "you're", "you'll"} for token in response_tokens) / token_count,
        min(r.count("!"), 20),
        min(r.count("?"), 20),
        float(starts_with_answer),
        float(any(cue in lower for cue in (
            "in summary", "to summarize", "overall", "in conclusion"
        ))),
        float(any(cue in lower for cue in (
            "correction:", "to clarify", "more precisely", "i should clarify"
        ))),
        min(p.count("?"), 20),
        float(any(cue in p.lower() for cue in (
            "explain", "why", "how does", "what causes"
        ))),
        float(any(cue in p.lower() for cue in (
            "step by step", "steps", "instructions", "procedure"
        ))),
        substantive_sentence_ratio,
        min(token_count / max(1, sentence_count), 200),
        float(not asks_for_code or has_code),
        float(not asks_for_list or bullet_count > 0),
        float(not asks_for_table or has_table),
        float(not asks_for_explanation or has_explanation),
        float(not asks_for_comparison or has_comparison),
    ]
    return names, [_bounded(value) for value in values]
