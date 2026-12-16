import re

WORD_RE = re.compile(r"[a-zA-Z0-9]+")
STOPWORDS = set(
    "a an the and or but if then so because as at by for from in into of on "
    "to up with about after all am are is was were be been being do does did "
    "have has had can could may might must shall should will would this that "
    "these those it its i me my we our you your he she they them their what "
    "which who when where why how not no very more most some any each than "
    "too also just only there here".split()
)

def _words(text):
    return [word.lower() for word in WORD_RE.findall(text)]

def _latest_user_text(prompt):
    matches = re.findall(
        r"(?ims)^\s*User:\s*(.*?)(?=^\s*(?:Assistant|User):|\Z)",
        prompt
    )
    return matches[-1].strip() if matches else prompt

def features(prompt, response):
    user_text = _latest_user_text(prompt)
    prompt_words = _words(user_text)
    response_words = _words(response)

    prompt_terms = {
        word for word in prompt_words
        if word not in STOPWORDS and len(word) > 1
    }
    response_terms = {
        word for word in response_words
        if word not in STOPWORDS and len(word) > 1
    }
    shared = prompt_terms & response_terms
    overlap_count = len(shared)
    coverage = overlap_count / max(1, len(prompt_terms))
    precision = overlap_count / max(1, len(response_terms))
    jaccard = overlap_count / max(1, len(prompt_terms | response_terms))


    prompt_lower = user_text.lower()
    response_lower = response.lower()

    asks_list = bool(re.search(r"\b(list|give me|name|enumerate|examples)\b", prompt_lower))
    asks_steps = bool(re.search(r"\b(how do i|how to|steps|procedure|instructions)\b", prompt_lower))
    asks_explanation = bool(re.search(r"\b(explain|why|what is|what are|describe)\b", prompt_lower))
    asks_code = bool(re.search(r"\b(code|implement|program|function|python|javascript|sql)\b", prompt_lower))
    asks_comparison = bool(re.search(r"\b(compare|difference|versus|vs)\b", prompt_lower))
    asks_yes_no = bool(re.search(r"\b(is|are|do|does|did|can|could|should|would|will)\b", prompt_lower))

    bullet_count = sum(
        1 for line in response.splitlines()
        if re.match(r"\s*(?:[-*+]|\d+[.)])\s+", line)
    )
    sentence_count = len(re.findall(r"[.!?]+", response))
    paragraph_count = sum(
        1 for part in re.split(r"\n\s*\n", response.strip()) if part.strip()
    )
    response_word_count = len(response_words)
    lexical_diversity = len(set(response_words)) / max(1, response_word_count)
    average_sentence_length = response_word_count / max(1, sentence_count)
    asks_examples = bool(re.search(
        r"\b(example|examples|for instance|such as)\b", prompt_lower
    ))
    provides_examples = bool(re.search(
        r"\b(for example|for instance|such as|e\.g\.)\b", response_lower
    ) or bullet_count >= 2)
    starts_with_yes_no = bool(re.match(r"\s*(yes|no)\b", response_lower))
    format_requested = bool(re.search(
        r"\b(json|csv|table|markdown|bullet points|numbered list)\b",
        prompt_lower
    ))
    format_followed = bool(
        (re.search(r"\bjson\b", prompt_lower) and re.search(r"[{\[]", response))
        or (re.search(r"\bcsv\b", prompt_lower) and "," in response)
        or (re.search(r"\btable\b", prompt_lower) and "|" in response)
        or (re.search(r"\bmarkdown\b", prompt_lower) and
            (bool(re.search(r"(?m)^\s{0,3}#{1,6}\s+", response)) or "`" in response))
        or (re.search(r"\bbullet points\b", prompt_lower) and bullet_count > 0)
        or (re.search(r"\bnumbered list\b", prompt_lower) and
            bool(re.search(r"(?m)^\s*\d+[.)]\s+", response)))
    )

    fence_marker = "`" * 3
    has_code = fence_marker in response or bool(
        re.search(r"^\s{4,}\S", response, re.M)
    )
    has_direct_opening = bool(re.match(
        r"\s*(yes|no|the answer|you can|you should|it is|this is|"
        r"to do this|here is|here's)\b",
        response_lower
    ))
    has_reasoning_signal = bool(re.search(
        r"\b(because|since|for example|for instance|this means|which means)\b",
        response_lower
    ))
    has_refusal = bool(re.search(
        r"\b(i can't help|i cannot help|unable to assist|"
        r"can't provide|cannot provide|not able to)\b",
        response_lower
    ))

    values = [
        ("content_word_coverage", coverage),
        ("response_content_precision", precision),
        ("content_word_jaccard", jaccard),
        ("response_words_per_prompt_content_word_capped", float(min(response_word_count / max(1, len(prompt_terms)), 100))),
        ("response_sentence_count_capped", float(min(sentence_count, 20))),
        ("response_lexical_diversity", float(lexical_diversity)),
        ("response_bullet_count_capped", float(min(bullet_count, 20))),
        ("has_bullets", float(bullet_count > 0)),
        ("has_heading", float(bool(re.search(r"(?m)^\s{0,3}#{1,6}\s+\S", response)))),
        ("has_code", float(has_code)),
        ("has_numeric_detail", float(bool(re.search(r"\d", response)))),
        ("has_url", float(bool(re.search(r"https?://|www\.", response)))),
        ("has_direct_answer_opening", float(has_direct_opening)),
        ("has_reasoning_signal", float(has_reasoning_signal)),
        ("has_second_person", float(bool(re.search(r"\b(you|your)\b", response_lower)))),
        ("has_refusal_signal", float(has_refusal)),
        ("has_apology", float(bool(re.search(r"\b(sorry|apologize|apologies)\b", response_lower)))),
        ("has_hedging", float(bool(re.search(r"\b(maybe|perhaps|possibly|uncertain)\b", response_lower)))),
        ("user_requests_list", float(asks_list)),
        ("list_request_with_bullets", float(asks_list and bullet_count > 0)),
        ("user_requests_steps", float(asks_steps)),
        ("steps_request_with_list_format", float(
            asks_steps and bool(re.search(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+", response))
        )),
        ("user_requests_explanation", float(asks_explanation)),
        ("explanation_request_with_reasoning_signal", float(asks_explanation and has_reasoning_signal)),
        ("user_requests_code", float(asks_code)),
        ("code_request_with_code", float(asks_code and has_code)),
        ("user_requests_comparison", float(asks_comparison)),
        ("user_asks_yes_no_question", float(asks_yes_no)),
        ("user_requests_examples", float(asks_examples)),
        ("examples_request_with_examples_or_bullets", float(asks_examples and provides_examples)),
        ("yes_no_question_with_direct_yes_no", float(asks_yes_no and starts_with_yes_no)),
        ("requested_response_length_matched", float(
            (
                bool(re.search(r"\b(brief|briefly|concise|concisely|short answer|in a few words|one sentence)\b", prompt_lower))
                and response_word_count <= 100
            ) or (
                bool(re.search(r"\b(in detail|detailed|comprehensive|thorough)\b", prompt_lower))
                and response_word_count >= 100
            )
        )),
    ]
    return [name for name, value in values], [float(value) for name, value in values]
