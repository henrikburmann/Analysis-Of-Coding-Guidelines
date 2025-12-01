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

import re
import requests
from bs4 import BeautifulSoup
import yake

def extract_keywords_from_url(url, max_keywords=10,
                              weight_title=3,
                              weight_pre_h2_paras=2):
    # --- Fetch and parse ---
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # --- Clean up irrelevant elements ---
    for tag in soup(['script', 'style', 'nav', 'footer', 'aside', 'form', 'noscript', 'header']):
        tag.decompose()
    for tag in soup.select('.acs-side-bar, #breadcrumbs, .codeContent, .author, .page-metadata, .wiki-footer'):
        tag.decompose()

    # --- Cut everything after first <h3> "Automated detection" ---
    cutoff_h3 = soup.find(lambda t: t.name == "h3" and "automated detection" in t.get_text(strip=True).lower())
    if cutoff_h3:
        for el in [cutoff_h3] + list(cutoff_h3.find_all_next()):
            el.decompose()

    # --- Identify <p> before first "Noncompliant"/"Compliant" <h2> ---
    first_h2 = soup.find(
        lambda t: t.name == "h2" and t.get_text(strip=True).lower().startswith(("noncompliant", "compliant"))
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

    # --- Title ---
    title_txt = ""
    if soup.find("h1"):
        title_txt = soup.find("h1").get_text(" ", strip=True)
    elif soup.find("title"):
        title_txt = soup.find("title").get_text(" ", strip=True)

    # --- Weighted text assembly ---
    pre_h2_blob = " ".join(pre_h2_paragraphs)
    main_text = soup.get_text(" ", strip=True)
    weighted_text = ""
    if title_txt:
        weighted_text += (title_txt + " ") * weight_title
    if pre_h2_blob:
        weighted_text += (pre_h2_blob + " ") * weight_pre_h2_paras
    weighted_text += main_text

    cleaned = re.sub(r"\s+", " ", weighted_text).strip()

    # --- YAKE extraction ---
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, dedupLim=0.9, top=max_keywords)
    keywords = kw_extractor.extract_keywords(cleaned)
    keywords.sort(key=lambda x: x[1])
    return keywords

if __name__ == "__main__":
    url = "https://wiki.sei.cmu.edu/confluence/display/java/LCK01-J.+Do+not+synchronize+on+objects+that+may+be+reused"
    kws = extract_keywords_from_url(url, max_keywords=15)
    print("\nTop keywords (no lemmatization):\n")
    for kw, score in kws:
        print(f"{kw:30s} {score:.6f}")
