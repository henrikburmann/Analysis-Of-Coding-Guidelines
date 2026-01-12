from PIL import Image, ImageDraw, ImageFont
import os

INPUT_FOLDER = "./karate_louvain_final"


def combine_images_steps_rows(
    step_rows,
    row_titles,
    output="combined.png",
    padding=20,
    title_padding=30,
    bg_color=(255, 255, 255),
    title_color=(0, 0, 0)
):
    """
    Each STEP is one row.
    A large, centered title is drawn ABOVE each row.
    """

    if len(step_rows) != len(row_titles):
        raise ValueError("step_rows and row_titles must have the same length")

    # ---- Load images ----
    loaded_rows = [[Image.open(p) for p in row] for row in step_rows]

    # ---- Normalize image size ----
    w = min(img.width for row in loaded_rows for img in row)
    h = min(img.height for row in loaded_rows for img in row)
    loaded_rows = [[img.resize((w, h), Image.LANCZOS) for img in row] for row in loaded_rows]

    max_cols = max(len(row) for row in loaded_rows)

    # ---- Font (large) ----
    try:
        font = ImageFont.truetype("arial.ttf", 100)
    except IOError:
        font = ImageFont.load_default()

    dummy = Image.new("RGB", (10, 10))
    draw_dummy = ImageDraw.Draw(dummy)

    title_heights = [
        draw_dummy.textbbox((0, 0), title, font=font)[3]
        for title in row_titles
    ]

    # ---- Canvas size ----
    total_width = max_cols * w + (max_cols + 1) * padding
    total_height = sum(title_heights) + len(title_heights) * title_padding
    total_height += len(loaded_rows) * h + (len(loaded_rows) + 1) * padding

    canvas = Image.new("RGB", (total_width, total_height), bg_color)
    draw = ImageDraw.Draw(canvas)

    y_cursor = padding

    for row_imgs, title, title_h in zip(loaded_rows, row_titles, title_heights):
        # ---- Draw title (centered) ----
        title_bbox = draw.textbbox((0, 0), title, font=font)
        title_w = title_bbox[2] - title_bbox[0]

        title_x = (total_width - title_w) // 2
        draw.text((title_x, y_cursor), title, fill=title_color, font=font)

        y_cursor += title_h + title_padding

        # ---- Draw images ----
        if len(row_imgs) == 1 and max_cols > 1:
            x = (total_width - w) // 2
            canvas.paste(row_imgs[0], (x, y_cursor))
        else:
            row_width = len(row_imgs) * w + (len(row_imgs) - 1) * padding
            x_start = (total_width - row_width) // 2
            for i, img in enumerate(row_imgs):
                x = x_start + i * (w + padding)
                canvas.paste(img, (x, y_cursor))

        y_cursor += h + padding

    canvas.save(output, dpi=(300, 300))
    print(f"Saved: {output}")


if __name__ == "__main__":
    step_rows = [
        [f"{INPUT_FOLDER}/01_step0_initial_weighted.png"],

        [
            f"{INPUT_FOLDER}/02_step1_original_clean.png",
            f"{INPUT_FOLDER}/03_step1_aggregated.png",
        ],

        [
            f"{INPUT_FOLDER}/04_step2_original_clean.png",
            f"{INPUT_FOLDER}/04_step2_aggregated.png",
        ],

        # [f"{INPUT_FOLDER}/99_real_outcome.png"],
    ]

    row_titles = [
        "Step 0",
        "Step 1",
        "Step 2",
        # "Actual club split",
    ]

    combine_images_steps_rows(
        step_rows,
        row_titles,
        output="final_steps_centered_titles.png",
        padding=20,
        title_padding=30,
    )
