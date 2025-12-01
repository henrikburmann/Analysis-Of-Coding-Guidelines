import pandas as pd
import re

# === CONFIG ===
INPUT_FILE = "RuleURLs.csv"     # Your input file
OUTPUT_FILE = "RuleURLs_clean.csv"    # Cleaned output

# Map month abbreviations (as Excel often uses)
MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
    "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12"
}


def normalize_rule_code(val: str) -> str:
    """
    Cleans and standardizes rule codes of the format:
      - '00 - 01' (kept)
      - '01-Jan' → '01 - 01'
      - 'Mar-13' → '03 - 13'
      - 'R00 - 50' (kept)
    """
    if pd.isna(val):
        return ""
    s = str(val).strip()

    # already correct → return as-is
    if re.match(r"^[A-Z]?\d{2}\s*-\s*\d{2}$", s):
        return re.sub(r"\s*-\s*", " - ", s)

    # e.g., 01-Jan or 04-Feb
    match = re.match(r"^(\d{1,2})[-\s]*(\w{3})$", s, re.IGNORECASE)
    if match:
        prefix, mon = match.groups()
        mon = mon.lower()[:3]
        if mon in MONTH_MAP:
            return f"{int(prefix):02d} - {MONTH_MAP[mon]}"

    # e.g., Mar-13 or May-15
    match = re.match(r"^(\w{3})[-\s]*(\d{1,2})$", s, re.IGNORECASE)
    if match:
        mon, suffix = match.groups()
        mon = mon.lower()[:3]
        if mon in MONTH_MAP:
            return f"{MONTH_MAP[mon]} - {int(suffix):02d}"

    # if something like 'R01-Feb'
    match = re.match(r"^(R\d{2})[-\s]*(\w{3})$", s, re.IGNORECASE)
    if match:
        prefix, mon = match.groups()
        mon = mon.lower()[:3]
        if mon in MONTH_MAP:
            return f"{prefix} - {MONTH_MAP[mon]}"

    # fallback: extract two numeric parts
    nums = re.findall(r"\d{1,2}", s)
    if len(nums) >= 2:
        return f"{int(nums[0]):02d} - {int(nums[1]):02d}"

    return s


def main():
    df = pd.read_csv(INPUT_FILE, header=None, names=["Rule code", "URL"], dtype=str)
    df["Rule code"] = df["Rule code"].apply(normalize_rule_code)
    df.to_csv(OUTPUT_FILE, index=False, header=False)
    print(f"✅ Cleaned rule codes saved to '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main()
