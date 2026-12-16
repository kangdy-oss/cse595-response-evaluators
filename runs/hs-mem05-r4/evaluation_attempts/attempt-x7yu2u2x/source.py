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
    lexical_diversity = (
        len(set(response_words)) / len(response_words)
        if response_words else 0.0
    )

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
    prompt_bigrams = set(zip(prompt_words, prompt_words[1:]))
    response_bigrams = set(zip(response_words, response_words[1:]))
    bigram_overlap = len(prompt_bigrams & response_bigrams) / max(
        1, len(prompt_bigrams | response_bigrams)
    )

    prompt_lower = user_text.lower()
    response_lower = response.lower()

    asks_list = bool(re.search(r"\b(list|give me|name|enumerate|examples)\b", prompt_lower))
    asks_steps = bool(re.search(r"\b(how do i|how to|steps|procedure|instructions)\b", prompt_lower))
    asks_explanation = bool(re.search(r"\b(explain|why|what is|what are|describe)\b", prompt_lower))
    asks_code = bool(re.search(r"\b(code|implement|program|function|python|javascript|sql)\b", prompt_lower))
    asks_comparison = bool(re.search(r"\b(compare|difference|versus|vs)\b", prompt_lower))
    requested_format = re.search(r"\b(json|table|csv)\b", prompt_lower)
    response_matches_format = bool(
        requested_format and (
            (requested_format.group(1) == "json" and
             bool(re.search(r"^\s*[\[{]", response)))
            or (requested_format.group(1) == "table" and "|" in response)
            or (requested_format.group(1) == "csv" and
                bool(re.search(r"^[^,\n]+,[^,\n]+", response, re.M)))
        )
    )
    asks_definition = bool(re.search(
        r"\b(what is|what are|define|meaning of|definition of)\b",
        prompt_lower
    ))
    gives_definition = bool(re.search(
        r"\b(is defined as|means|refers to|is a type of|is the process of)\b",
        response_lower
    ))
    asks_recommendation = bool(re.search(
        r"\b(recommend|recommendation|should i|which .* (?:choose|use|pick)|"
        r"what .* (?:choose|use|pick))\b", prompt_lower
    ))
    gives_recommendation = bool(re.search(
        r"\b(i recommend|my recommendation|you should|i would choose|"
        r"best option|i suggest)\b", response_lower
    ))

    bullet_count = sum(
        1 for line in response.splitlines()
        if re.match(r"\s*(?:[-*+]|\d+[.)])\s+", line)
    )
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
    asks_examples = bool(re.search(
        r"\b(examples?|instances?|such as|like)\b", prompt_lower
    ))
    has_example_signal = bool(re.search(
        r"\b(for example|for instance|e\.g\.|such as|including|one example)\b",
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
        ("shared_content_word_count_capped", float(min(overlap_count, 30))),
        ("response_lexical_diversity", float(lexical_diversity)),
        ("response_sentence_count_capped", float(min(sentence_count, 20))),
        ("response_paragraph_count_capped", float(min(paragraph_count, 10))),
        ("response_bullet_count_capped", float(min(bullet_count, 20))),
        ("has_bullets", float(bullet_count > 0)),
        ("has_heading", float(bool(re.search(r"(?m)^\s{0,3}#{1,6}\s+\S", response)))),
        ("has_code", float(has_code)),
        ("explicit_format_request_followed", float(response_matches_format)),
        ("recommendation_request_with_recommendation", float(
            asks_recommendation and gives_recommendation
        )),
        ("has_direct_answer_opening", float(has_direct_opening)),
        ("has_reasoning_signal", float(has_reasoning_signal)),
        ("prompt_response_bigram_overlap", float(bigram_overlap)),
        ("user_requests_examples", float(asks_examples)),
        ("response_has_example_signal", float(has_example_signal)),
        ("examples_request_with_example_signal", float(asks_examples and has_example_signal)),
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
        ("definition_request_with_definition", float(
            asks_definition and gives_definition
        )),
    ]
    return [name for name, value in values], [float(value) for name, value in values]
