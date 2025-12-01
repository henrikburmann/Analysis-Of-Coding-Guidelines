from sei_extractor_core import process_url_csv, default_normalize

if __name__ == "__main__":
    process_url_csv(
        input_csv="RuleURLs.csv",
        output_xlsx="Keywords_NoLemma.xlsx",
        normalize_func=default_normalize,
        max_keywords=5
    )
