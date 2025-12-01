import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize
from sei_extractor_core import process_url_csv

# Ensure NLTK resources
for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng", "wordnet"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

def _get_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('N'): return wordnet.NOUN
    elif tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN

def lemmatize_text(text):
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(w.lower(), _get_wordnet_pos(pos)) for w, pos in tagged]
    return " ".join(lemmas)

if __name__ == "__main__":
    process_url_csv(
        input_csv="RuleURLs.csv",
        output_xlsx="Results/Keywords_Lemma_N3.xlsx",
        normalize_func=lemmatize_text,
        max_keywords=4
    )
