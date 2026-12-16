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
    target_bigrams = set(zip(target_tokens, target_tokens[1:]))
    response_bigrams = set(zip(response_tokens, response_tokens[1:]))

    token_count = max(1, len(response_tokens))
    lower = r.lower()
    lines = [line.strip() for line in r.splitlines() if line.strip()]
    sentence_count = len(_SENTENCE_RE.findall(r))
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
    prompt_requests_list = bool(re.search(
        r"\b(?:list|bullet points|enumerate|give me several|name \d+)\b",
        target.lower(),
    ))
    response_has_list = bool(bullet_count or heading_count)
    prompt_requests_comparison = bool(re.search(
        r"\b(?:compare|comparison|difference|differences|versus|vs\.?)\b",
        target.lower(),
    ))
    response_has_comparison = bool(re.search(
        r"\b(?:whereas|while|unlike|compared with|in contrast|both)\b",
        lower,
    ))
    prompt_requests_code = bool(re.search(
        r"\b(?:code|program|script|function|implement|write a class)\b",
        target.lower(),
    ))
    response_has_code = bool(
        code_fence_count
        or re.search(r"^\s{4,}\S", r, re.M)
        or re.search(r"\b(?:def|class|function|const|let|import)\b", lower)
    )

    def cue_count(words):
        return sum(token in words for token in response_tokens)

    names = [
        "target_prompt_word_overlap",
        "response_prompt_word_precision",
        "target_prompt_bigram_overlap",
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
        "prompt_requests_code",
        "response_first_person_ratio",
        "response_second_person_ratio",
        "brevity_request_with_concise_response",
        "json_request_with_json_response",
        "response_starts_with_answer",
        "response_has_conclusion_cue",
        "response_code_format_matches_request",
        "prompt_requests_definition",
        "definition_request_with_definition",
        "prompt_requests_explanation",
        "prompt_requests_steps",
        "response_line_count",
        "response_average_sentence_length",
        "prompt_requests_list",
        "response_has_list",
        "list_format_matches_request",
        "comparison_request_with_comparative_answer",
    ]

    starts_with_answer = lower.lstrip().startswith((
        "yes", "no", "the answer", "to ", "you can", "here", "first",
        "it is", "this is", "in short",
    ))
    values = [
        len(target_content & response_content) / max(1, len(target_content)),
        len(target_content & response_content) / max(1, len(response_content)),
        len(target_bigrams & response_bigrams) / max(1, len(target_bigrams)),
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
        float(prompt_requests_code),
        sum(token in {"i", "me", "my", "we", "us", "our"} for token in response_tokens) / token_count,
        sum(token in {"you", "your", "you're", "you'll"} for token in response_tokens) / token_count,
        float(
            bool(re.search(r"\b(?:briefly|concisely|in a few words|short answer)\b", target.lower()))
            and token_count <= 100
        ),
        float(
            bool(re.search(r"\bjson\b", target.lower()))
            and bool(re.search(r"^\s*(?:\{|\[|" + fence_marker + r"\s*json\b)", r, re.I))
        ),
        float(starts_with_answer),
        float(any(cue in lower for cue in (
            "in summary", "to summarize", "overall", "in conclusion"
        ))),
        float(prompt_requests_code and response_has_code),
        float(bool(re.search(r"\b(?:define|definition|meaning of|what does .* mean)\b", target.lower()))),
        float(
            bool(re.search(r"\b(?:define|definition|meaning of|what does .* mean)\b", target.lower()))
            and bool(re.search(r"\b(?:means|refers to|defined as|is the term for)\b", lower))
        ),
        float(any(cue in p.lower() for cue in (
            "explain", "why", "how does", "what causes"
        ))),
        float(any(cue in p.lower() for cue in (
            "step by step", "steps", "instructions", "procedure"
        ))),
        min(len(r.splitlines()), 100),
        min(token_count / max(1, sentence_count), 200),
        float(prompt_requests_list),
        float(response_has_list),
        float(prompt_requests_list and response_has_list),
        float(prompt_requests_comparison and response_has_comparison),
    ]
    return names, [_bounded(value) for value in values]
