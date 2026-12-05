"""
build_full_dataset.py
=====================
Full dataset builder for Qwen 2.5-VL fine-tuning.

Builds a properly-formatted JSONL dataset using the complete Bharani Research
wheat disease image dataset (~24,693 images across 9 classes), applying:

  • Class-aware sampling to cap over-represented classes
  • Rich, detailed per-class answers with visual reasoning cues
  • LLaMA-Factory-compatible ShareGPT message format (messages / images)
  • 90 / 10 train / val split with stratification
  • Dataset statistics summary

Usage:
    python build_full_dataset.py

Outputs:
    full_dataset/
        train.jsonl   – training split
        val.jsonl     – validation split
        images/       – COPIES of selected images (named <class>_<idx>.<ext>)
        stats.json    – per-class image counts
"""

import os
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SOURCE_DIR  = Path(os.environ.get("WHEAT_SOURCE_DIR", "Bharani Research"))   # raw images, one folder per class
TARGET_DIR  = Path(os.environ.get("WHEAT_TARGET_DIR", "full_dataset"))
IMAGE_DIR   = TARGET_DIR / "images"
TRAIN_JSONL = TARGET_DIR / "train.jsonl"
VAL_JSONL   = TARGET_DIR / "val.jsonl"
STATS_JSON  = TARGET_DIR / "stats.json"

# ─────────────────────────────────────────────────────────────────────────────
# SAMPLING LIMITS  (set to None to use ALL images in that class)
# Over-represented classes are capped to keep training time manageable while
# preserving the rarer co-infection samples entirely.
# ─────────────────────────────────────────────────────────────────────────────
MAX_PER_CLASS = {
    "Brown rust":                      1500,
    "Brown rust + Yellow rust":        1422,   # use all
    "Brown + yellow + PM":              950,   # use all (rarest)
    "Healthy":                         1500,
    "Leaf blgiht":                     1500,   # note: folder name has typo
    "Powdery mildew":                  1500,
    "Stem rust":                       1500,
    "Yellow rust":                     1500,
    "Yellow rust + Powdery mildew":     654,   # use all
}

# ─────────────────────────────────────────────────────────────────────────────
# DISEASE KNOWLEDGE BASE
# Maps source folder name → (display_name, sci_name, visual_reasoning, recs)
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_MAP = {
    "Brown rust": (
        "Brown rust",
        "Puccinia triticina",
        (
            "Scattered, randomly distributed orange-brown circular pustules on "
            "the leaf surface WITHOUT any linear stripe pattern. Ruptured "
            "epidermis releasing powdery urediniospores. Yellowish (chlorotic) "
            "halo often surrounds each pustule. Pustules rupture early, exposing "
            "brick-red to cinnamon-brown powdery spore masses. Distribution is "
            "random across the leaf lamina — the key differentiator from Yellow "
            "rust whose pustules follow veins."
        ),
        (
            "1. Apply triazole fungicides (propiconazole / tebuconazole) at first "
            "sign.\n"
            "2. Follow-up with strobilurin application for systemic protection.\n"
            "3. Ensure adequate plant spacing for air circulation.\n"
            "4. Remove and destroy severely infected leaves to reduce spore load.\n"
            "5. Rotate crops next season and use certified disease-free seed."
        ),
    ),
    "Brown rust + Yellow rust": (
        "Brown rust + Yellow rust",
        "Co-infection: Puccinia triticina + Puccinia striiformis f. sp. tritici",
        (
            "DUAL RUST INFECTION visible simultaneously: (a) scattered "
            "orange-brown circular pustules distributed randomly across the leaf "
            "(Brown rust), AND (b) bright yellow-to-orange pustules arranged in "
            "distinct parallel linear stripes along leaf veins (Yellow rust). "
            "Both pustule types are clearly distinguishable by colour and spatial "
            "arrangement. Epidermis ruptured at pustule sites."
        ),
        (
            "1. Apply a broad-spectrum fungicide effective against BOTH rust species "
            "(e.g. combination triazole + strobilurin).\n"
            "2. Begin treatment IMMEDIATELY — dual infections escalate rapidly.\n"
            "3. Remove severely infected plant material.\n"
            "4. Apply follow-up spray 14 days after first treatment.\n"
            "5. Source resistant varieties for future plantings."
        ),
    ),
    "Brown + yellow + PM": (
        "Brown rust + Yellow rust + Powdery mildew",
        "Triple co-infection: P. triticina + P. striiformis + Blumeria graminis",
        (
            "TRIPLE CO-INFECTION — the most severe infection state: (a) scattered "
            "orange-brown rust pustules, (b) linear yellow striped rust pustules "
            "along veins, AND (c) white-to-grey fluffy cotton-like powdery fungal "
            "colonies on the upper leaf surface. All three pathogen signatures "
            "present simultaneously. Leaf tissue severely compromised — necrosis "
            "and chlorosis extensive."
        ),
        (
            "1. Apply combination systemic fungicide targeting all three pathogens.\n"
            "2. IMMEDIATE action is critical — advanced multi-pathogen infection.\n"
            "3. Remove and destroy heavily infected crop sections.\n"
            "4. Improve drainage and reduce irrigation frequency.\n"
            "5. Consult agricultural extension officer for an Integrated Pest "
            "Management (IPM) strategy."
        ),
    ),
    "Healthy": (
        "Healthy",
        "N/A — No pathogen detected",
        (
            "Leaf tissue is uniformly green with NO visible disease symptoms. "
            "Absolutely no pustules, lesions, powdery growth, or chlorotic patches "
            "are present. Leaf surface is intact, smooth, and turgid. Colour is "
            "homogeneous — no yellowing or browning. Vein pattern is normal and "
            "uninterrupted."
        ),
        (
            "1. Continue standard agronomic practices.\n"
            "2. Monitor fields weekly as preventive measure during humid weather.\n"
            "3. Maintain proper crop spacing for ventilation.\n"
            "4. Avoid excessive nitrogen fertilisation (promotes susceptibility).\n"
            "5. Use certified disease-free seed next season."
        ),
    ),
    "Leaf blgiht": (   # folder name has typo — match exactly
        "Leaf blight",
        "Bipolaris sorokiniana / Alternaria triticina",
        (
            "Elongated, oval-to-irregular DARK BROWN necrotic lesions with lighter "
            "tan or grey centres. Lesion margins are distinctly dark brown to black "
            "and often surrounded by a yellow halo. Lesions beginning to coalesce, "
            "indicating active disease spread. Fungal sporulation may give lesion "
            "centres a greyish powdery appearance. Does NOT show raised pustules — "
            "differentiates from rusts."
        ),
        (
            "1. Apply mancozeb or propiconazole at first appearance of lesions.\n"
            "2. Remove and burn infected plant material immediately.\n"
            "3. Avoid overhead irrigation — switch to drip irrigation.\n"
            "4. Treat seeds with fungicide dressing before next planting.\n"
            "5. Rotate with non-host crops to break the disease cycle."
        ),
    ),
    "Powdery mildew": (
        "Powdery mildew",
        "Blumeria graminis f. sp. tritici",
        (
            "WHITE-TO-GREYISH fluffy, cotton-like powdery fungal colonies on the "
            "UPPER leaf surface (occasionally on lower surface in heavy infections). "
            "Colonies initially appear as separate circular patches that later merge. "
            "Dark cleistothecia (spherical fruiting bodies) appear as tiny black dots "
            "embedded in older white colonies. Leaf tissue beneath colonies yellows "
            "and eventually dies. NO raised pustules — key difference from rusts."
        ),
        (
            "1. Apply sulfur-based fungicides or triadimefon at earliest signs.\n"
            "2. Reduce nitrogen fertilisation — excess nitrogen increases "
            "susceptibility.\n"
            "3. Increase plant spacing to reduce canopy humidity.\n"
            "4. Select powdery mildew-resistant varieties.\n"
            "5. Scout fields at stem elongation stage for early detection."
        ),
    ),
    "Stem rust": (
        "Stem rust",
        "Puccinia graminis f. sp. tritici",
        (
            "Large, DARK REDDISH-BROWN to near-black pustules on stem, leaf sheath, "
            "and occasionally leaf blade. TORN and ragged epidermis around each "
            "pustule is the KEY diagnostic feature — edges are frayed/lacerated. "
            "Pustules often coalesce into large irregular dark patches. Spore masses "
            "are dark brick-red. Severely infected stems may lodge (collapse). "
            "Occurs on BOTH surfaces of leaf but predominantly on stems."
        ),
        (
            "1. Apply tebuconazole or propiconazole IMMEDIATELY — stem rust can "
            "devastate a crop within days.\n"
            "2. Eradicate alternative hosts (common barberry Berberis vulgaris) "
            "near fields.\n"
            "3. Use stem rust-resistant wheat varieties as the primary long-term "
            "strategy.\n"
            "4. In severe cases, consider early harvest to minimise crop loss.\n"
            "5. Report outbreaks to the local agricultural department."
        ),
    ),
    "Yellow rust": (
        "Yellow rust",
        "Puccinia striiformis f. sp. tritici",
        (
            "BRIGHT YELLOW-TO-ORANGE-YELLOW pustules arranged in DISTINCT PARALLEL "
            "LINEAR STRIPES precisely following leaf vein orientation — this striped "
            "pattern is the definitive diagnostic feature. Chlorotic (yellow) streaks "
            "visible between pustule rows. Leaf beginning to dry from tip downward in "
            "advanced infections. Pustules remain covered by epidermis for longer "
            "than Brown rust pustules. Favoured by cool, humid conditions."
        ),
        (
            "1. Apply systemic triazole fungicides at VERY FIRST SIGN — do not delay.\n"
            "2. Yellow rust spreads explosively in cool, humid conditions — treat "
            "entire field, not just affected patches.\n"
            "3. Apply second treatment 14–21 days after first if conditions persist.\n"
            "4. Use Yellow rust-resistant varieties for future seasons.\n"
            "5. Ensure adequate potassium nutrition (improves host resistance)."
        ),
    ),
    "Yellow rust + Powdery mildew": (
        "Yellow rust + Powdery mildew",
        "Co-infection: Puccinia striiformis + Blumeria graminis f. sp. tritici",
        (
            "CO-INFECTION with two distinct and simultaneous symptom types: "
            "(a) bright yellow pustules in linear stripes ALONG VEINS (Yellow rust), "
            "AND (b) white fluffy powdery mycelial patches scattered on the leaf "
            "surface (Powdery mildew). Both pathogens are simultaneously active. "
            "Leaf surface shows intermingled yellow striped pustules and white "
            "cottony growth — each identifiable by their respective morphology."
        ),
        (
            "1. Apply combination fungicide effective against BOTH rust and mildew.\n"
            "2. Cool, humid weather accelerates both diseases simultaneously — "
            "act quickly.\n"
            "3. Improve air circulation through canopy management.\n"
            "4. Apply follow-up treatment 14 days after initial spray.\n"
            "5. Choose dual-resistant varieties for future seasons."
        ),
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a highly precise agricultural diagnostic AI specialising in wheat \
disease identification, trained on thousands of wheat disease images from the \
Bharani Research dataset.

Diagnostic Cheat Sheet:
- Yellow Rust      : Bright YELLOW pustules in distinct LINEAR STRIPES along leaf veins.
- Brown Rust       : Scattered, RANDOM orange-brown circular pustules (NO stripes).
- Powdery Mildew   : WHITE/GRAY FLUFFY powdery fungal patches on leaf surface; NO raised pustules.
- Leaf Blight      : DARK BROWN OVAL lesions with lighter tan/grey centres and dark margins; NO pustules.
- Stem Rust        : LARGE DARK REDDISH-BROWN pustules with RAGGED TORN epidermis edges; mainly on stems.
- Healthy          : UNIFORM GREEN with NO pustules, lesions, or fungal growth whatsoever.
- Co-infections    : Look for MULTIPLE symptom types present SIMULTANEOUSLY on the same leaf.

Always output your diagnosis in the strict 4-part format shown below.\
"""

USER_TEXT = (
    "What disease is affecting this wheat crop? "
    "Analyse the image carefully and provide the diagnosis "
    "in the strict 4-part format:\n"
    "[Answer]\n[Classification]\n[Reasoning]\n[Recommendations]"
)


def build_answer(display_name, sci_name, reasoning, recs):
    return (
        f"[Answer]\n{display_name}\n\n"
        f"[Classification]\n{sci_name}\n\n"
        f"[Reasoning]\n{reasoning}\n\n"
        f"[Recommendations]\n{recs}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def gather_images(source_dir: Path):
    """Return {folder_name: [Path, ...]} for every class folder."""
    class_images = {}
    for folder in sorted(source_dir.iterdir()):
        if not folder.is_dir():
            continue
        imgs = [p for p in folder.iterdir() if p.suffix in IMG_EXTS]
        if imgs:
            class_images[folder.name] = imgs
    return class_images


def make_entry(new_filename: str, display_name, sci_name, reasoning, recs):
    """Build a single LLaMA-Factory ShareGPT entry."""
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": f"<image>\n{USER_TEXT}"},
            {"role": "assistant", "content": build_answer(
                display_name, sci_name, reasoning, recs)},
        ],
        "images": [new_filename],
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def build_dataset():
    random.seed(42)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    class_images = gather_images(SOURCE_DIR)

    print("=" * 65)
    print("  SOURCE DATASET SUMMARY")
    print("=" * 65)
    for folder_name, imgs in class_images.items():
        cap = MAX_PER_CLASS.get(folder_name, len(imgs))
        selected = min(cap, len(imgs))
        info = DISEASE_MAP.get(folder_name)
        display = info[0] if info else folder_name
        print(f"  {display:<45s}: {len(imgs):5d}  ->  using {selected}")
    print("=" * 65)

    all_entries = []
    stats = {}

    for folder_name, imgs in class_images.items():
        info = DISEASE_MAP.get(folder_name)
        if info is None:
            print(f"  [SKIP] No mapping for folder: '{folder_name}'")
            continue

        display_name, sci_name, reasoning, recs = info
        cap = MAX_PER_CLASS.get(folder_name, len(imgs))
        selected_imgs = random.sample(imgs, min(cap, len(imgs)))

        # Use a safe filesystem name (folder_name may contain special chars)
        safe_class = (
            folder_name.replace(" ", "_")
                       .replace("+", "plus")
                       .replace("/", "_")
        )

        for idx, img_path in enumerate(selected_imgs):
            new_filename = f"{safe_class}_{idx:04d}.jpg" # Convert all to JPG to save space
            dst = IMAGE_DIR / new_filename
            
            # Open, resize, and save as compressed JPEG
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    img.thumbnail((768, 768), Image.Resampling.LANCZOS)
                    img.save(dst, "JPEG", quality=85)
            except Exception as e:
                print(f"  [ERROR] Failed to process {img_path}: {e}")
                continue
                
            entry = make_entry(new_filename, display_name, sci_name,
                               reasoning, recs)
            all_entries.append(entry)

        stats[display_name] = len(selected_imgs)
        print(f"  [OK] {display_name}: {len(selected_imgs)} images copied")

    # ── Shuffle and split ────────────────────────────────────────────────────
    random.shuffle(all_entries)
    split_idx   = int(0.9 * len(all_entries))
    train_split = all_entries[:split_idx]
    val_split   = all_entries[split_idx:]

    # ── Write JSONL ──────────────────────────────────────────────────────────
    with open(TRAIN_JSONL, "w", encoding="utf-8") as f:
        for entry in train_split:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(VAL_JSONL, "w", encoding="utf-8") as f:
        for entry in val_split:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 65)
    print(f"  TOTAL entries  : {len(all_entries)}")
    print(f"  TRAIN entries  : {len(train_split)}")
    print(f"  VAL   entries  : {len(val_split)}")
    print(f"  Images dir     : {IMAGE_DIR}")
    print(f"  train.jsonl    : {TRAIN_JSONL}")
    print(f"  val.jsonl      : {VAL_JSONL}")
    print("=" * 65)
    print()
    print("  Per-class breakdown:")
    for cls, cnt in sorted(stats.items()):
        print(f"    {cls:<50s}: {cnt}")
    print()
    print("  Next step: zip 'full_dataset' and upload to Colab.")


if __name__ == "__main__":
    build_dataset()
