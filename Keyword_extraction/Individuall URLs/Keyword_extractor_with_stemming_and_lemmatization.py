#This file extracts keywords from the URLs of the rules of the SEI CERT Java Coding Standard ruleset. 
# Each keyword is assigneed a score based on its relevance to the content of the page.
# This score is calculated based on:
# - the frequency of the keyword in the text
# - the position of the keyword in the text
# - The casing of the keyword (Proper nouns and technical terms are often capitalized)
# - The word's context. If it appears with different words each time it is likely more relevant
# - Distribution accross the document (the more evenly distributed the more relevant)
# The lower the score the more relevant the keyword is to the content of the page. Scores are page dependent and cannot be compared across pages.

# Keyword extractor for SEI CERT Java rules
# - Cuts everything from the first <h3> that contains "Automated detection"
# - Puts extra weight on <p> paragraphs that occur BEFORE the first <h2>
#   starting with "Noncompliant" or "Compliant"
# - Weights the <h1> title as well
# - Uses hybrid normalization (lemmatize + stem) to collapse morphological variants

import re
import requests
import yake
from bs4 import BeautifulSoup

# NLTK: lemmatize + stem
import nltk
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize

# Ensure required NLTK resources (new + old names) are present
for pkg in ["punkt", "punkt_tab",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",
            "wordnet"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

def _get_wordnet_pos(treebank_tag: str):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

def _normalize_text(text: str) -> str:
    """Lemmatize (with POS) then stem to merge noun/verb derivations."""
    lemmatizer = WordNetLemmatizer()
    stemmer = PorterStemmer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(t.lower(), _get_wordnet_pos(pos)) for t, pos in tagged]
    stems = [stemmer.stem(w) for w in lemmas]
    return " ".join(stems)

def extract_keywords_from_url(url: str, max_keywords: int = 10,
                              weight_title: int = 4,
                              weight_pre_h2_paras: int = 3):
    # --- Fetch ---
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # --- Remove irrelevant containers early ---
    for tag in soup(['script', 'style', 'nav', 'footer', 'aside', 'form', 'noscript', 'header']):
        tag.decompose()

    # Remove specific clutter by selector (tweak as needed for SEI)
    for tag in soup.select('.acs-side-bar, #breadcrumbs, .codeContent, .author, .page-metadata, .wiki-footer'):
        tag.decompose()

    # --- HARD CUTOFF: remove everything from the first <h3> containing "Automated detection" ---
    cutoff_h3 = soup.find(lambda t: t.name == "h3" and "automated detection" in t.get_text(strip=True).lower())
    if cutoff_h3:
        # Collect the cutoff node itself + all following nodes and remove
        to_remove = [cutoff_h3] + list(cutoff_h3.find_all_next())
        for el in to_remove:
            el.decompose()

    # --- Identify the first H2 starting with "Noncompliant" or "Compliant" (for weighting only) ---
    first_h2 = soup.find(
        lambda t: t.name == "h2" and t.get_text(strip=True).lower().startswith(("noncompliant", "compliant"))
    )

    # Gather all <p> that appear BEFORE that h2 (in document order)
    pre_h2_paragraphs = []
    if first_h2:
        # Iterate through the DOM in order, collect <p> until we hit the target h2
        for el in soup.find_all(True):
            if el is first_h2:
                break
            if el.name == "p":
                txt = el.get_text(" ", strip=True)
                if txt:
                    pre_h2_paragraphs.append(txt)
    else:
        # If there's no such H2, consider all <p> as "pre-H2"
        for p in soup.find_all("p"):
            txt = p.get_text(" ", strip=True)
            if txt:
                pre_h2_paragraphs.append(txt)

    # --- Title (weight separately) ---
    title_txt = ""
    h1 = soup.find("h1")
    if h1:
        title_txt = h1.get_text(" ", strip=True)
    else:
        ttag = soup.find("title")
        if ttag:
            title_txt = ttag.get_text(" ", strip=True)

    # --- Build weighted text ---
    #  - Title repeated weight_title times
    #  - The concatenated pre-H2 paragraphs repeated weight_pre_h2_paras times
    #  - The full remaining text (post-clean, post-cutoff) once
    main_text = soup.get_text(" ", strip=True)
    pre_h2_blob = " ".join(pre_h2_paragraphs)

    weighted_text = ""
    if title_txt:
        weighted_text += (title_txt + " ") * max(1, weight_title)
    if pre_h2_blob:
        weighted_text += (pre_h2_blob + " ") * max(1, weight_pre_h2_paras)
    weighted_text += main_text

    # --- Clean & normalize ---
    cleaned = re.sub(r"\s+", " ", weighted_text).strip()
    normalized = _normalize_text(cleaned)

    # --- YAKE extraction (unigram by default; set n=2 for bigrams if you want) ---
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, dedupLim=0.9, top=max_keywords)
    keywords = kw_extractor.extract_keywords(normalized)
    keywords.sort(key=lambda x: x[1])  # lower score = more important

    return keywords

if __name__ == "__main__":
    url = "https://wiki.sei.cmu.edu/confluence/display/java/LCK01-J.+Do+not+synchronize+on+objects+that+may+be+reused"
    kws = extract_keywords_from_url(url, max_keywords=15)
    print("\nTop keywords:\n")
    for kw, score in kws:
        print(f"{kw:30s} {score:.6f}")
