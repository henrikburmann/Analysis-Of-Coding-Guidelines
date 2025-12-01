# Keyword extractor for SEI CERT Java rules (lemmatization only)
# Cuts everything from <h3> "Automated detection" onward.
# Gives extra weight to <p> before first <h2> starting with "Noncompliant"/"Compliant".

import re
import requests
import yake
from bs4 import BeautifulSoup

# --- NLTK for lemmatization ---
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize

# Ensure resources are present
for pkg in ["punkt", "punkt_tab",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",
            "wordnet"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

def _get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

def lemmatize_text(text):
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(w.lower(), _get_wordnet_pos(pos)) for w, pos in tagged]
    return " ".join(lemmas)

def extract_keywords_from_url(url, max_keywords=10,
                              weight_title=1,
                              weight_pre_h2_paras=1):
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
    lemmatized = lemmatize_text(cleaned)

    # --- YAKE extraction ---
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, dedupLim=0.9, top=max_keywords)
    keywords = kw_extractor.extract_keywords(lemmatized)
    keywords.sort(key=lambda x: x[1])
    return keywords

if __name__ == "__main__":
    url = "https://wiki.sei.cmu.edu/confluence/display/java/LCK01-J.+Do+not+synchronize+on+objects+that+may+be+reused"
    kws = extract_keywords_from_url(url, max_keywords=15)
    print("\nTop keywords (lemmatization only):\n")
    for kw, score in kws:
        print(f"{kw:30s} {score:.6f}")
