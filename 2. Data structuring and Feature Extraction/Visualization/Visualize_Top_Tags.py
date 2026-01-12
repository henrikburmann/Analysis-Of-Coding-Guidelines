import pandas as pd
import matplotlib.pyplot as plt
import os


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
NUM_TOP_DESCRIPTORS = 15

INPUT_DIR_TAGS_P1 = "../Output/Phase 1"
INPUT_DIR_TAGS_P2 = "../Output/Phase 2"

OUTPUT_DIR_P1 = "../Output/Visualization/Top_Descriptors/Phase 1"
OUTPUT_DIR_P2 = "../Output/Visualization/Top_Descriptors/Phase 2"

os.makedirs(OUTPUT_DIR_P1, exist_ok=True)
os.makedirs(OUTPUT_DIR_P2, exist_ok=True)


RUNS = [
    {
        "label": "Phase_1 - All_Guidelines",
        "input_file": "Extracted_Tags_All_Guidelines.csv",
        "input_dir": INPUT_DIR_TAGS_P1,
        "output_dir": OUTPUT_DIR_P1,
    },
    {
        "label": "Phase_1 - Only_Rules",
        "input_file": "Extracted_Tags_Only_Rules.csv",
        "input_dir": INPUT_DIR_TAGS_P1,
        "output_dir": OUTPUT_DIR_P1,
    },
    {
        "label": "Phase_2 - All_Guidelines",
        "input_file": "Extracted_Tags_All_Guidelines.csv",
        "input_dir": INPUT_DIR_TAGS_P2,
        "output_dir": OUTPUT_DIR_P2,
    },
    {
        "label": "Phase_2 - Only_Rules",
        "input_file": "Extracted_Tags_Only_Rules.csv",
        "input_dir": INPUT_DIR_TAGS_P2,
        "output_dir": OUTPUT_DIR_P2,
    },
]


# --------------------------------------------------
# FUNCTION: plot top X descriptors
# --------------------------------------------------
def plot_top_descr(input_path, output_dir, label):
    print(f"Processing: {label}")

    df = pd.read_csv(input_path, sep=None, engine="python")

    descriptor_cols = df.columns[1:]
    df[descriptor_cols] = df[descriptor_cols].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)

    counts = df[descriptor_cols].sum()
    top_10 = counts.sort_values(ascending=False).head(NUM_TOP_DESCRIPTORS)

    plt.figure(figsize=(NUM_TOP_DESCRIPTORS, 6))
    top_10.sort_values().plot(
        kind="barh",
        color="lightcoral",
        edgecolor="black"
    )

    # plt.xlabel("Number of occurrences - Guideline set A ")
    plt.ylabel("Tag")
    #To add title back uncomment the next line
    # plt.title(f"Top {NUM_TOP_DESCRIPTORS} most tags\n({label.replace('_', ' ')})")
    plt.tight_layout()

    out_path = os.path.join(
        output_dir,
        f"top_{NUM_TOP_DESCRIPTORS}_{label}.pdf"
    )
    plt.savefig(out_path, format="pdf")
    plt.close()

    print(f"Saved: {out_path}")


# --------------------------------------------------
# RUN ALL 4 ITERATIONS
# --------------------------------------------------
if __name__ == "__main__":
    for run in RUNS:
        input_path = os.path.join(run["input_dir"], run["input_file"])
        plot_top_descr(
            input_path=input_path,
            output_dir=run["output_dir"],
            label=run["label"]
        )

    print("\nAll plots generated successfully.")
