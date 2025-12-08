# Keyword extractor for SEI CERT Java rules with WordNet lemmatization.
# Cuts everything from certain <h2> sections onward.
# Gives extra weight to <p> before first <h2> starting with "Noncompliant"/"Compliant".
#
# This version merges:
# - The NLTK-based lemmatization from File 1
# - The extraction / CSV → XLSX pipeline from File 2
#
# Running this file directly will:
#   - Read "RuleURLs.csv" (columns: RuleCode, URL)
#   - Extract lemmatized keywords
#   - Write "Results/Keywords_Lemma_N3.xlsx"

import re
import requests
import yake
import pandas as pd
from bs4 import BeautifulSoup
from typing import Callable

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize

# ---------------------------------------------------
# Ensure NLTK resources
# ---------------------------------------------------
for pkg in [
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "wordnet",
]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        # Ignore if download fails; assume resources are already present
        pass


# ---------------------------------------------------
# Lemmatization utilities
# ---------------------------------------------------
def _get_wordnet_pos(tag: str):
    """Map POS tag to WordNet POS tag."""
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def lemmatize_text(text: str) -> str:
    """Lemmatize input text using NLTK + WordNet."""
    if not text:
        return ""
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(w.lower(), _get_wordnet_pos(pos)) for w, pos in tagged]
    return " ".join(lemmas)


# ---------------------------------------------------
# Basic normalization fallback (unused by default)
# ---------------------------------------------------
def default_normalize(text: str) -> str:
    """Fallback normalization (no lemmatization or stemming)."""
    return text


# ---------------------------------------------------
# HTML cleanup and weighting
# ---------------------------------------------------
def clean_and_weight_html(
    url: str,
    weight_title: int = 3,
    weight_pre_h2_paras: int = 2,
) -> str:
    """Fetch page, clean unwanted HTML, cut after certain sections, and assemble weighted text."""
    # --- Fetch ---
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # --- Clean up irrelevant elements ---
    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "aside",
            "form",
            "noscript",
            "header",
        ]
    ):
        tag.decompose()
    for tag in soup.select(
        ".acs-side-bar, #breadcrumbs, "
        ".codeContent, .author, "
        ".page-metadata, .wiki-footer"
    ):
        tag.decompose()

    # --- Cut everything after first <h2> with one of the target section titles ---
    cutoff_h2 = soup.find(
        lambda t: t.name == "h2"
        and any(
            key in t.get_text(strip=True).lower()
            for key in [
                "risk assessment",
                "automated detection",
                "related vulnerabilities",
                "bibliography",
            ]
        )
    )
    if cutoff_h2:
        for el in [cutoff_h2] + list(cutoff_h2.find_all_next()):
            el.decompose()

    # --- Collect paragraphs before first <h2> Non/Compliant ---
    first_h2 = soup.find(
        lambda t: t.name == "h2"
        and t.get_text(strip=True).lower().startswith(("noncompliant", "compliant"))
    )

    pre_h2_paragraphs = []
    if first_h2:
        for el in soup.find_all(True):
            if el is first_h2:
                break
            if el.name == "p":
                txt = el.get_text(" ", strip=True)
                if txt:
                    pre_h2_paragraphs.append(txt)
    else:
        for p in soup.find_all("p"):
            txt = p.get_text(" ", strip=True)
            if txt:
                pre_h2_paragraphs.append(txt)

    pre_h2_blob = " ".join(pre_h2_paragraphs)

    # --- Title text ---
    title_txt = ""
    if soup.find("h1"):
        title_txt = soup.find("h1").get_text(" ", strip=True)
    elif soup.find("title"):
        title_txt = soup.find("title").get_text(" ", strip=True)

    # --- Weighted text ---
    main_text = soup.get_text(" ", strip=True)
    weighted_text = ""
    if title_txt:
        weighted_text += (title_txt + " ") * weight_title
    if pre_h2_blob:
        weighted_text += (pre_h2_blob + " ") * weight_pre_h2_paras
    weighted_text += main_text

    cleaned = re.sub(r"\s+", " ", weighted_text).strip()
    return cleaned


# ---------------------------------------------------
# Single-page keyword extraction
# ---------------------------------------------------
def extract_keywords_from_url(
    url: str,
    max_keywords: int = 10,
    normalize_func: Callable[[str], str] = lemmatize_text,
    weight_title: int = 3,
    weight_pre_h2_paras: int = 2,
):
    """Generic keyword extraction pipeline (lemmatization by default).

    If one of the extracted words is 'java' or 'code', it is skipped
    and the next best keyword is used instead.
    """
    text = clean_and_weight_html(url, weight_title, weight_pre_h2_paras)
    normalized = normalize_func(text)

    extra_margin = 5
    raw_top = max_keywords + extra_margin

    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=1,
        dedupLim=0.9,
        top=raw_top,
    )
    keywords = kw_extractor.extract_keywords(normalized)
    keywords.sort(key=lambda x: x[1])  # lower score = more relevant

    # Filter out unwanted generic terms
    banned = {"java", "code"}
    filtered = [
        (kw, score)
        for kw, score in keywords
        if kw.strip().lower() not in banned
    ]

    # Return only up to max_keywords after filtering
    return filtered[:max_keywords]


# ---------------------------------------------------
# Batch CSV processor → XLSX
# ---------------------------------------------------
def process_url_csv(
    input_csv: str,
    output_xlsx: str,
    normalize_func: Callable[[str], str] = lemmatize_text,
    max_keywords: int = 4,
    weight_title: int = 3,
    weight_pre_h2_paras: int = 2,
):
    """
    Reads a CSV with [RuleCode, URL], extracts keywords and scores, and writes to XLSX.
    Output columns:
        Rule code | K1 | K2 | K3 | K4 | S1 | S2 | S3 | S4
    """
    df = pd.read_csv(input_csv, header=None, dtype=str)
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns: RuleCode, URL")

    out_data = []

    for i, (rule, url) in enumerate(df.iloc[:, :2].values, 1):
        try:
            print(f"[{i}/{len(df)}] Processing {rule} ...")

            # Extract keyword tuples: [(keyword, score), ...]
            kws = extract_keywords_from_url(
                url,
                max_keywords=max_keywords,
                normalize_func=normalize_func,
                weight_title=weight_title,
                weight_pre_h2_paras=weight_pre_h2_paras,
            )

            # Ensure exactly max_keywords elements (pad if needed)
            kws = kws[:max_keywords]
            while len(kws) < max_keywords:
                kws.append(("", ""))

            # Split into separate lists
            keywords_only = [kw for kw, _ in kws]
            scores_only   = [score for _, score in kws]

            row = [rule] + keywords_only + scores_only
            out_data.append(row)

        except Exception as e:
            print(f"❌ Failed for {rule}: {e}")
            empty_keywords = [""] * max_keywords
            empty_scores = [""] * max_keywords
            out_data.append([rule] + empty_keywords + empty_scores)

    # Build column headers
    kw_cols = [f"Keyword {i}" for i in range(1, max_keywords + 1)]
    score_cols = [f"Score Keyword {i}" for i in range(1, max_keywords + 1)]
    col_names = ["Rule code"] + kw_cols + score_cols

    # Save
    out_df = pd.DataFrame(out_data, columns=col_names)
    out_df.to_excel(output_xlsx, index=False)

    print(f"\n✅ Saved extracted keywords + scores to '{output_xlsx}'")

    

# ---------------------------------------------------
# Script entry point (replicates File 1 behavior)
# ---------------------------------------------------
if __name__ == "__main__":
    process_url_csv(
        input_csv="RuleURLs.csv",
        output_xlsx="Output/Extracted_Keywords.xlsx",
        normalize_func=lemmatize_text,
        max_keywords=4,
    )
