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
    target_bigrams = set(zip(target_tokens, target_tokens[1:]))
    response_bigrams = list(zip(response_tokens, response_tokens[1:]))
    response_content = {
        token for token in response_tokens
        if token not in _STOP_WORDS and len(token) > 2
    }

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
    target_lower = target.lower()
    asks_for_list = bool(re.search(
        r"\b(?:list|bullet points|enumerate)\b", target_lower
    ))
    asks_for_table = bool(re.search(r"\btable|tabular\b", target_lower))
    gives_table = bool(re.search(r"\|.*\|", r)) or bool(
        re.search(r"\b(?:column|row)\b", lower)
    )
    asks_for_explanation = bool(re.search(
        r"\b(?:explain|why|how does|how do|what causes)\b", target_lower
    ))
    asks_for_concise = bool(re.search(
        r"\b(?:briefly|be concise|keep it short|one sentence|in a few words)\b",
        target_lower
    ))
    asks_yes_no = bool(re.search(
        r"\b(?:yes or no|answer yes|answer no|is it|are they|does it|can i|should i)\b",
        target_lower
    ))
    gives_explanation = bool(re.search(
        r"\b(?:because|since|therefore|this means|as a result|the reason)\b",
        lower
    ))
    asks_code = bool(re.search(
        r"\b(?:code|coding|program|function|script|implement|debug|"
        r"python|javascript|java|sql)\b", target_lower
    ))
    gives_code = bool(code_fence_count or re.search(
        r"\b(?:def|class|return|import|function|const|select)\b|=>|</?\w+>",
        lower
    ))
    asks_examples = bool(re.search(
        r"\b(?:example|examples|illustrate)\b", target_lower
    ))
    gives_example = bool(re.search(
        r"\b(?:example|examples|for instance|such as)\b", lower
    ))
    asks_json = bool(re.search(r"\bjson\b", target_lower))
    asks_one_sentence = bool(re.search(
        r"\b(?:one sentence|single sentence)\b", target_lower
    ))
    format_request_followed = (
        (asks_json and r.lstrip().startswith(("{", "[")) and
         r.rstrip().endswith(("}", "]"))) or
        (asks_one_sentence and sentence_count == 1)
    )

    def cue_count(words):
        return sum(token in words for token in response_tokens)

    names = [
        "target_prompt_word_overlap",
        "target_prompt_phrase_overlap",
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
        "response_politeness_ratio",
        "response_first_person_ratio",
        "response_second_person_ratio",
        "code_request_with_code_response",
        "response_question_count",
        "response_starts_with_answer",
        "response_has_conclusion_cue",
        "example_request_with_example_response",
        "prompt_question_mark_count",
        "prompt_requests_explanation",
        "prompt_requests_steps",
        "response_line_count",
        "response_average_sentence_length",
        "requested_list_format_used",
        "requested_table_format_used",
        "prompt_explanation_answered",
        "prompt_causal_answer_reasoning",
        "concise_request_with_short_response",
        "yes_no_request_with_direct_answer",
    ]

    starts_with_answer = lower.lstrip().startswith((
        "yes", "no", "the answer", "to ", "you can", "here", "first",
        "it is", "this is", "in short",
    ))
    values = [
        len(target_content & response_content) / max(1, len(target_content)),
        sum(pair in target_bigrams for pair in response_bigrams) / max(1, len(response_bigrams)),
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
        cue_count(_POLITE_WORDS) / token_count,
        sum(token in {"i", "me", "my", "we", "us", "our"} for token in response_tokens) / token_count,
        sum(token in {"you", "your", "you're", "you'll"} for token in response_tokens) / token_count,
        float(asks_code and gives_code),
        min(r.count("?"), 20),
        float(starts_with_answer),
        float(any(cue in lower for cue in (
            "in summary", "to summarize", "overall", "in conclusion"
        ))),
        float(asks_examples and gives_example),
        min(p.count("?"), 20),
        float(any(cue in p.lower() for cue in (
            "explain", "why", "how does", "what causes"
        ))),
        float(any(cue in p.lower() for cue in (
            "step by step", "steps", "instructions", "procedure"
        ))),
        min(len(r.splitlines()), 100),
        min(token_count / max(1, sentence_count), 200),
        float(asks_for_list and bullet_count > 0),
        float(asks_for_table and gives_table),
        float(asks_for_explanation and sentence_count > 0),
        float(bool(re.search(r"\b(?:why|what causes)\b", target_lower)) and gives_explanation),
        float(asks_for_concise and token_count <= 35),
        float(asks_yes_no and lower.lstrip().startswith(("yes", "no"))),
    ]
    return names, [_bounded(value) for value in values]
