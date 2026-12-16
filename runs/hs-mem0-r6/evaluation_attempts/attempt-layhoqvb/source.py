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
        if prompt_words[i] in prompt_terms and prompt_words[i + 1] in prompt_terms
    }
    response_bigrams = {
        (response_words[i], response_words[i + 1])
        for i in range(len(response_words) - 1)
        if response_words[i] in response_terms and response_words[i + 1] in response_terms
    }
    bigram_coverage = len(prompt_bigrams & response_bigrams) / max(1, len(prompt_bigrams))
    opening_text = re.split(r"[.!?]+", response, maxsplit=1)[0]
    opening_terms = {
        word for word in _words(opening_text)
        if word not in STOPWORDS and len(word) > 1
    }
    opening_coverage = len(prompt_terms & opening_terms) / max(1, len(prompt_terms))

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
    requested_count_match = re.search(
        r"\b(?:give|list|name|provide)\s+(?:me\s+)?(?:the\s+)?"
        r"(?:top\s+)?(2|3|4|5|6|7|8|9|10|two|three|four|five|six|seven|eight|nine|ten)\b",
        prompt_lower
    )
    requested_count = 0
    if requested_count_match:
        count_word = requested_count_match.group(1)
        requested_count = int(count_word) if count_word.isdigit() else {
            "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10
        }[count_word]
    sentence_count = len(re.findall(r"[.!?]+", response))
    paragraph_count = sum(
        1 for part in re.split(r"\n\s*\n", response.strip()) if part.strip()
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
    has_example = bool(re.search(
        r"\b(for example|for instance|such as|e\.g\.)\b", response_lower
    ))
    has_actionable_guidance = bool(re.search(
        r"\b(try|use|start by|first,|you can|you should|make sure to)\b",
        response_lower
    ))
    prompt_is_question = "?" in user_text
    has_refusal = bool(re.search(
        r"\b(i can't help|i cannot help|unable to assist|"
        r"can't provide|cannot provide|not able to)\b",
        response_lower
    ))

    values = [
        ("content_word_coverage", coverage),
        ("response_content_precision", precision),
        ("content_word_jaccard", jaccard),
        ("shared_content_word_count_capped", float(min(overlap_count, 30))),
        ("response_sentence_count_capped", float(min(sentence_count, 20))),
        ("prompt_content_bigram_coverage", bigram_coverage),
        ("response_bullet_count_capped", float(min(bullet_count, 20))),
        ("has_bullets", float(bullet_count > 0)),
        ("requested_item_count_met", float(
            requested_count > 0 and bullet_count >= requested_count
        )),
        ("has_heading", float(bool(re.search(r"(?m)^\s{0,3}#{1,6}\s+\S", response)))),
        ("has_code", float(has_code)),
        ("has_numeric_detail", float(bool(re.search(r"\d", response)))),
        ("response_unique_word_ratio", len(set(response_words)) / max(1, len(response_words))),
        ("has_direct_answer_opening", float(has_direct_opening)),
        ("has_reasoning_signal", float(has_reasoning_signal)),
        ("comparison_request_with_contrast_signal", float(
            asks_comparison and bool(re.search(
                r"\b(whereas|while|unlike|in contrast|compared with|"
                r"on the other hand|difference)\b",
                response_lower
            ))
        )),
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
        ("brevity_request_with_concise_response", float(
            bool(re.search(r"\b(?:briefly|be concise|keep it short|in a few words|"
                           r"short answer|quick answer)\b", prompt_lower))
            and len(response_words) <= 100
        )),
        ("response_gives_concrete_example", float(has_example)),
        ("response_offers_actionable_guidance", float(has_actionable_guidance)),
        ("question_prompt_with_direct_answer_opening", float(
            prompt_is_question and has_direct_opening
        )),
    ]
    return [name for name, value in values], [float(value) for name, value in values]
