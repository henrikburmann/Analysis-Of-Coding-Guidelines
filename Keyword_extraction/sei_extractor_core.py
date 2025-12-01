#This file extracts keywords from the URLs of the rules of the SEI CERT Java Coding Standard ruleset. 
# Each keyword is assigneed a score based on its relevance to the content of the page.
# This score is calculated based on:
# - the frequency of the keyword in the text
# - the position of the keyword in the text
# - The casing of the keyword (Proper nouns and technical terms are often capitalized)
# - The word's context. If it appears with different words each time it is likely more relevant
# - Distribution accross the document (the more evenly distributed the more relevant)
# The lower the score the more relevant the keyword is to the content of the page. Scores are page dependent and cannot be compared across pages.


# Keyword extractor for SEI CERT Java rules (no lemmatization or stemming)
# Cuts everything from <h3> "Automated detection" onward.
# Gives extra weight to <p> before first <h2> starting with "Noncompliant"/"Compliant".

"""
Shared core for SEI CERT keyword extraction.
"""

import re
import requests
import yake
import pandas as pd
from bs4 import BeautifulSoup
from typing import Callable

# ---------------------------------------------------
# Basic normalization fallback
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
    """Fetch page, clean unwanted HTML, cut after 'Bibliography'
       and assemble weighted text."""
    # --- Fetch ---
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # --- Clean up irrelevant elements ---
    for tag in soup(["script", "style", "nav", "footer", "aside",
                     "form", "noscript", "header"]):
        tag.decompose()
    for tag in soup.select(".acs-side-bar, #breadcrumbs, "
                           ".codeContent, .author, "
                           ".page-metadata, .wiki-footer"):
        tag.decompose()

    # --- Cut everything after first <h2> 'Bibliography' ---
    cutoff_h2 = soup.find(
        lambda t: t.name == "h2"
        and ("Risk Assesment" or "Automated Detection" or "Related Vulnerabilities" or "Bibliography") in t.get_text(strip=True).lower()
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
    normalize_func: Callable[[str], str] = default_normalize,
    weight_title: int = 3,
    weight_pre_h2_paras: int = 2,
):
    """Generic keyword extraction pipeline."""
    text = clean_and_weight_html(url, weight_title, weight_pre_h2_paras)
    normalized = normalize_func(text)
    kw_extractor = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.9, top=max_keywords)
    keywords = kw_extractor.extract_keywords(normalized)
    keywords.sort(key=lambda x: x[1])
    return keywords


# ---------------------------------------------------
# Batch CSV processor → XLSX
# ---------------------------------------------------
def process_url_csv(
    input_csv: str,
    output_xlsx: str,
    normalize_func: Callable[[str], str] = default_normalize,
    max_keywords: int = 4,
    weight_title: int = 3,
    weight_pre_h2_paras: int = 2,
):
    """
    Reads a CSV with [RuleCode, URL], extracts keywords, and writes to XLSX.
    Column A = RuleCode, Columns B.. = keywords (B = most important).
    """
    df = pd.read_csv(input_csv)
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns: RuleCode, URL")

    out_data = []
    for i, (rule, url) in enumerate(df.iloc[:, :2].values, 1):
        try:
            print(f"[{i}/{len(df)}] Processing {rule} ...")
            kws = extract_keywords_from_url(
                url, max_keywords=max_keywords,
                normalize_func=normalize_func,
                weight_title=weight_title,
                weight_pre_h2_paras=weight_pre_h2_paras,
            )
            sorted_words = [kw for kw, _ in kws]
            row = [rule] + sorted_words
            out_data.append(row)
        except Exception as e:
            print(f"❌ Failed for {rule}: {e}")
            out_data.append([rule, "ERROR"])

    # Determine max keyword count
    max_kw = max(len(r) for r in out_data)
    col_names = ["Rule code"] + [f"Keyword {i}" for i in range(1, max_kw)]

    out_df = pd.DataFrame(out_data, columns=col_names)
    out_df.to_excel(output_xlsx, index=False)
    print(f"\n✅ Saved extracted keywords to '{output_xlsx}'")
