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

    prompt_bigrams = {
        (prompt_words[i], prompt_words[i + 1])
        for i in range(len(prompt_words) - 1)
        if prompt_words[i] not in STOPWORDS and prompt_words[i + 1] not in STOPWORDS
    }
    response_bigrams = {
        (response_words[i], response_words[i + 1])
        for i in range(len(response_words) - 1)
        if response_words[i] not in STOPWORDS and response_words[i + 1] not in STOPWORDS
    }
    shared_bigrams = prompt_bigrams & response_bigrams
    bigram_coverage = len(shared_bigrams) / max(1, len(prompt_bigrams))
    bigram_precision = len(shared_bigrams) / max(1, len(response_bigrams))
    lexical_diversity = len(set(response_words)) / max(1, len(response_words))
    response_prompt_length_ratio = min(
        len(response_words) / max(1, len(prompt_words)), 5.0
    ) / 5.0

    prompt_lower = user_text.lower()
    response_lower = response.lower()

    asks_list = bool(re.search(r"\b(list|give me|name|enumerate|examples)\b", prompt_lower))
    asks_steps = bool(re.search(r"\b(how do i|how to|steps|procedure|instructions)\b", prompt_lower))
    asks_explanation = bool(re.search(r"\b(explain|why|what is|what are|describe)\b", prompt_lower))
    asks_code = bool(re.search(r"\b(code|implement|program|function|python|javascript|sql)\b", prompt_lower))
    asks_comparison = bool(re.search(r"\b(compare|difference|versus|vs)\b", prompt_lower))
    asks_definition = bool(re.search(
        r"\b(define|definition|what does .+ mean|meaning of)\b", prompt_lower
    ))
    asks_yes_no = bool(
        re.search(r"\b(?:is|are|do|does|did|can|could|should|would|will|has|have)\b", prompt_lower)
        and "?" in user_text
    )
    answers_yes_no = bool(re.match(r"\s*(?:yes|no)\b", response_lower))
    asks_for_number = bool(re.search(
        r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        prompt_lower
    ))

    bullet_count = sum(
        1 for line in response.splitlines()
        if re.match(r"\s*(?:[-*+]|\d+[.)])\s+", line)
    )
    sentence_count = len(re.findall(r"[.!?]+", response))
    asks_json = bool(re.search(r"\b(json|json format)\b", user_text, re.I))
    response_starts_json = bool(re.match(r"\s*[\[{]", response))
    asks_table = bool(re.search(r"\b(table|tabular format|in columns)\b", prompt_lower))
    response_has_table = bool(re.search(r"(?m)^\s*\|.+\|\s*$", response)) or bool(
        re.search(r"(?m)^\s*\S+\s*\t+\S+", response)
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
    has_definition_signal = bool(re.search(
        r"\b(means|refers to|is defined as|is a type of|is the)\b",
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
        ("prompt_bigram_coverage", bigram_coverage),
        ("response_bigram_precision", bigram_precision),
        ("response_lexical_diversity", lexical_diversity),
        ("response_prompt_length_ratio_capped", response_prompt_length_ratio),
        ("shared_content_word_count_capped", float(min(overlap_count, 30))),
        ("response_sentence_count_capped", float(min(sentence_count, 20))),
        ("json_request_with_json_response", float(asks_json and response_starts_json)),
        ("response_bullet_count_capped", float(min(bullet_count, 20))),
        ("has_bullets", float(bullet_count > 0)),
        ("table_request_with_table_response", float(asks_table and response_has_table)),
        ("has_code", float(has_code)),
        ("numeric_request_with_numeric_response", float(
            asks_for_number and bool(re.search(r"\d", response))
        )),
        ("definition_request_with_definition_signal", float(
            asks_definition and has_definition_signal
        )),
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
        ("direct_yes_no_answer_to_yes_no_question", float(
            asks_yes_no and answers_yes_no
        )),
    ]
    return [name for name, value in values], [float(value) for name, value in values]
