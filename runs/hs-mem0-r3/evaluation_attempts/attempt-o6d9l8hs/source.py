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
    asks_for_examples = bool(re.search(r"\b(?:example|examples|instance|instances)\b", target.lower()))
    response_gives_examples = bool(re.search(r"\b(?:for example|for instance|such as|e\.g\.)\b", lower))
    asks_for_code = bool(re.search(r"\b(?:code|script|program|function|implement)\b", target.lower()))
    response_has_code = bool(code_fence_count or re.search(r"^\s{4,}\S", r, re.M))
    prompt_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", target))
    response_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", r))
    requested_number_match = bool(prompt_numbers & response_numbers)

    def cue_count(words):
        return sum(token in words for token in response_tokens)

    names = [
        "target_prompt_word_overlap",
        "response_prompt_word_precision",
        "target_prompt_bigram_overlap",
        "response_unique_word_ratio",
        "response_sentence_count",
        "response_has_summary_cue",
        "response_bullet_count",
        "response_heading_count",
        "response_code_fence_count",
        "response_has_url",
        "response_number_token_ratio",
        "response_quality_cue_ratio",
        "response_hedge_ratio",
        "response_refusal_cue_ratio",
        "response_politeness_ratio",
        "response_first_person_ratio",
        "response_second_person_ratio",
        "request_example_match",
        "request_code_match",
        "response_starts_with_answer",
        "response_has_conclusion_cue",
        "requested_number_match",
        "response_ends_cleanly",
        "prompt_requests_explanation",
        "prompt_requests_steps",
        "briefness_request_with_long_response",
        "response_average_sentence_length",
        "prompt_requests_list",
        "response_has_list",
        "list_format_matches_request",
        "definition_request_with_definition_cue",
        "recommendation_request_with_recommendation_cue",
    ]

    asks_definition = bool(re.search(
        r"\b(?:define|definition|what does .{1,80} mean)\b", target.lower()
    ))
    response_defines = bool(re.search(
        r"\b(?:means|refers to|defined as|is called)\b", lower
    ))
    asks_recommendation = bool(re.search(
        r"\b(?:recommend|recommendation|what should i|which .* should|best option)\b",
        target.lower(),
    ))
    response_recommends = bool(re.search(
        r"\b(?:recommend|i suggest|you should|best option|i would choose)\b", lower
    ))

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
        float(any(cue in lower for cue in (
            "in summary", "to summarize", "in short", "briefly"
        ))),
        min(bullet_count, 100),
        min(heading_count, 100),
        min(code_fence_count, 20),
        float(bool(_URL_RE.search(r))),
        number_count / token_count,
        cue_count(_QUALITY_WORDS) / token_count,
        cue_count(_HEDGE_WORDS) / token_count,
        cue_count(_REFUSAL_WORDS) / token_count,
        cue_count(_POLITE_WORDS) / token_count,
        sum(token in {"i", "me", "my", "we", "us", "our"} for token in response_tokens) / token_count,
        sum(token in {"you", "your", "you're", "you'll"} for token in response_tokens) / token_count,
        float(asks_for_examples and response_gives_examples),
        float(asks_for_code and response_has_code),
        float(starts_with_answer),
        float(any(cue in lower for cue in (
            "in summary", "to summarize", "overall", "in conclusion"
        ))),
        float(requested_number_match),
        float(bool(re.search(r"[.!?][\"')\]]?\s*$", r.strip()))),
        float(any(cue in p.lower() for cue in (
            "explain", "why", "how does", "what causes"
        ))),
        float(any(cue in p.lower() for cue in (
            "step by step", "steps", "instructions", "procedure"
        ))),
        float(bool(re.search(r"\b(?:briefly|in brief|be concise|short answer|keep it short|summarize briefly)\b", target.lower())) and token_count > 100),
        min(token_count / max(1, sentence_count), 200),
        float(prompt_requests_list),
        float(response_has_list),
        float(prompt_requests_list and response_has_list),
        float(asks_definition and response_defines),
        float(asks_recommendation and response_recommends),
    ]
    return names, [_bounded(value) for value in values]
