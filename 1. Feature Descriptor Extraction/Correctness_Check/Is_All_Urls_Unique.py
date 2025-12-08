import pandas as pd

INPUT_FILE = "../Keyword_extraction/RuleURLs.csv"   # change to your file path

df = pd.read_csv(INPUT_FILE, header=None, dtype=str)

if df.shape[1] < 2:
    raise ValueError("CSV must contain at least two columns.")

urls = df[1].astype(str)   # second column

# Count occurrences
counts = urls.value_counts()

# Find duplicates
duplicates = counts[counts > 1]

if duplicates.empty:
    print("✅ All URLs are unique.")
else:
    print("❌ Found duplicate URLs:\n")
    for url, count in duplicates.items():
        print(f"{url}  --> {count} occurrences")


