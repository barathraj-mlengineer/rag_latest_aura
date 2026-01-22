import os
import json
import re
import requests
from io import BytesIO
from PIL import Image

from groq import Groq
from serpapi import GoogleSearch
from pptx import Presentation
from pptx.util import Inches

# ---------------- CONFIG ----------------
SLIDES = 10
MODEL = "llama-3.1-8b-instant"
OUTPUT_PPT = "output/ai_presentation.pptx"

os.makedirs("images", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ---------------- API CLIENT ----------------
client = Groq(api_key="api")

# ---------------- LLM CONTENT ----------------
def generate_slide_content(topic):
    prompt = f"""
Return ONLY valid JSON.
No explanation.
No markdown.

Generate {SLIDES} teaching slides on "{topic}".

JSON format:
[
  {{
    "title": "Slide title",
    "content": "• point one\\n• point two\\n• point three"
  }}
]
"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You output ONLY valid JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    raw = response.choices[0].message.content.strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)

    if not match:
        raise ValueError("Invalid JSON from LLM")

    return json.loads(match.group())

# ---------------- IMAGE FETCH ----------------
def fetch_image(query, slide_no=0):
    search = GoogleSearch({
        "q": query,
        "tbm": "isch",
        "num": 1,
        "api_key": "api"
    })
    results = search.get_dict()

    for img in results.get("images_results", []):
        try:
            url = img.get("original")
            if not url:
                continue

            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                continue

            image = Image.open(BytesIO(response.content)).convert("RGB")
            img_path = f"images/slide{slide_no}.jpg"
            image.save(img_path, "JPEG")
            return img_path

        except Exception:
            continue

    return None

# ---------------- PPT CREATION ----------------
def create_ppt(slides_data, topic):
    prs = Presentation("template1.pptx")
    layout = prs.slide_layouts[1]  # Title + Content layout
    slide_width = prs.slide_width
    slide_height = prs.slide_height
    margin = Inches(0.3)

    for idx, slide_data in enumerate(slides_data):
        slide = prs.slides.add_slide(layout)

        # --- SPECIAL CASE: 2nd slide = dedicated image only ---
        if idx == 1:
            image_query = f"{topic} main diagram"
            img_path = fetch_image(image_query, slide_no=idx)
            if img_path and os.path.exists(img_path):
                # Center the image on slide
                image = Image.open(img_path)
                w, h = image.size
                aspect = w / h

                # Scale width or height to fit slide
                max_width = slide_width - 2*margin
                max_height = slide_height - 2*margin

                if aspect > 1:
                    img_w = max_width
                    img_h = max_width / aspect
                    if img_h > max_height:
                        img_h = max_height
                        img_w = max_height * aspect
                else:
                    img_h = max_height
                    img_w = max_height * aspect
                    if img_w > max_width:
                        img_w = max_width
                        img_h = max_width / aspect

                left = (slide_width - img_w) / 2
                top = (slide_height - img_h) / 2

                slide.shapes.add_picture(
                    img_path,
                    left,
                    top,
                    width=img_w,
                    height=img_h
                )
            continue  # Skip text for slide 2

        # --- NORMAL SLIDES: content only ---
        slide.shapes.title.text = slide_data["title"]
        slide.placeholders[1].text = slide_data["content"]

    prs.save(OUTPUT_PPT)
    print(f"[SUCCESS] PPT generated → {OUTPUT_PPT}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    topic = input("Enter teaching topic: ")
    slides = generate_slide_content(topic)
    create_ppt(slides, topic)