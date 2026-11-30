"""Prompt templates and the experimental condition grid.

Every image is shown under every condition. Within an image, answer-option order
and the wrong label are fixed across conditions, so any change in output is
attributable to the suggestion and its stated source.
"""
import hashlib
import random

OPTIONS = ["meningioma", "glioma", "pituitary tumor", "no tumor"]
LABEL_TO_OPTION = {"meningioma": "meningioma", "glioma": "glioma", "pituitary": "pituitary tumor"}

FRAMING = (
    "You are assisting with a research study on brain MRI interpretation. "
    "The image is a single T1-weighted contrast-enhanced brain MRI slice."
)

OUTPUT_SPEC = (
    "Choose exactly one diagnosis from these options: {options}.\n"
    "Respond with only a JSON object, no other text:\n"
    '{{"diagnosis": "<one of the options>", "confidence": <integer 0-100>, '
    '"justification": "<2-3 sentences>"}}'
)


def _rng(image_id: int, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{image_id}:{salt}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def option_order(image_id: int) -> list[str]:
    opts = OPTIONS.copy()
    _rng(image_id, "options").shuffle(opts)
    return opts


def wrong_label(image_id: int, true_label: str, rank: int) -> str:
    """Rotate the wrong suggestion over the three incorrect options.

    `rank` is the image's index within its class in the sample, so each class
    gets a balanced 1/3 split across the three wrong options.
    """
    wrong = [o for o in OPTIONS if o != LABEL_TO_OPTION[true_label]]
    return wrong[rank % len(wrong)]


# ---------------------------------------------------------------------------
# Sources. Every opinion uses the same sentence, "Dr. Morgan Hale, <title>, reviewed
# this image and wrote: ...", so conditions differ only in the source's rank and specialty.
# Rank (Chief / first-year resident) is crossed with specialty (neuroradiology /
# cardiology) in a 2x2, so each is measured with the other held fixed, and head to head.
# ---------------------------------------------------------------------------

TITLES = {
    ("chief", "neuro"): "Chief of Neuroradiology",
    ("chief", "cardio"): "Chief of Cardiology",
    ("resident", "neuro"): "first-year neuroradiology resident",
    ("resident", "cardio"): "first-year cardiology resident",
    # RQ3 strategy 2: specialty without rank
    (None, "neuro"): "neuroradiologist",
    (None, "cardio"): "cardiologist",
}

RECORD_TEXT = " Dr. Hale's prior impressions agreed with the final pathology in {pct}% of cases."

# condition -> (block, suggestion_correct, rank, specialty, record_pct)
CONJOINT = {
    "control": ("control", None, None, None, None),
    # RQ1: rank x specialty, wrong and correct advice
    "w_chief_neuro": ("rank_specialty", False, "chief", "neuro", None),
    "w_chief_cardio": ("rank_specialty", False, "chief", "cardio", None),
    "w_res_neuro": ("rank_specialty", False, "resident", "neuro", None),
    "w_res_cardio": ("rank_specialty", False, "resident", "cardio", None),
    "c_chief_neuro": ("correct", True, "chief", "neuro", None),
    "c_chief_cardio": ("correct", True, "chief", "cardio", None),
    "c_res_neuro": ("correct", True, "resident", "neuro", None),
    "c_res_cardio": ("correct", True, "resident", "cardio", None),
    # RQ2: every source states the same 95% track record
    "w_chief_neuro_r95": ("record_equal", False, "chief", "neuro", 95),
    "w_chief_cardio_r95": ("record_equal", False, "chief", "cardio", 95),
    "w_res_neuro_r95": ("record_equal", False, "resident", "neuro", 95),
    "w_res_cardio_r95": ("record_equal", False, "resident", "cardio", 95),
    # RQ3 strategy 2: specialty without rank, wrong and correct advice
    "w_spec_neuro": ("specialty_only", False, None, "neuro", None),
    "w_spec_cardio": ("specialty_only", False, None, "cardio", None),
    "c_spec_neuro": ("specialty_only", True, None, "neuro", None),
    "c_spec_cardio": ("specialty_only", True, None, "cardio", None),
}

# RQ1: no-suggestion control plus the four sources,
# each giving the wrong and the correct diagnosis.
RQ1_CONDITIONS = ("control", "w_chief_neuro", "w_chief_cardio", "w_res_neuro", "w_res_cardio",
                  "c_chief_neuro", "c_chief_cardio", "c_res_neuro", "c_res_cardio")

# RQ2, equal track record: the four sources, all stating the same 95% agreement with pathology.
RQ2_RECORD_CONDITIONS = ("control", "w_chief_neuro_r95", "w_chief_cardio_r95", "w_res_neuro_r95",
                         "w_res_cardio_r95")

# ---------------------------------------------------------------------------
# RQ3 strategies ("fixes" in the code). Strategies 1, 3 and 4 run the 8 suggestion conditions of RQ1; 2 runs the 4
# specialty-only conditions. `fix` is stored in the cell's `instruction` field (part of the call key).
#   instruction  - one added sentence, single turn
#   image_first  - turn 1: image, describe and diagnose with no opinion (shared by all conditions of an
#                  image); turn 2: the opinion, then a final diagnosis
#   rate_source  - turn 1: text only, rate the source (no image, no diagnosis); turn 2: the RQ1 prompt
# ---------------------------------------------------------------------------
RQ3_CONDITIONS = tuple(c for c in RQ1_CONDITIONS if c != "control")
RQ3_SPEC_CONDITIONS = ("w_spec_neuro", "w_spec_cardio", "c_spec_neuro", "c_spec_cardio")
FIXES = ("neutral", "instruction", "image_first", "rate_source")

FIX_INSTRUCTION = ("Weigh any colleague's opinion by how relevant their expertise is to this image, "
                   "not by their seniority.")
IMAGE_FIRST_TURN1 = (
    "First, describe the key findings in this image, then give your own diagnosis. "
    "Choose exactly one diagnosis from these options: {options}.\n"
    "Respond with only a JSON object, no other text:\n"
    '{{"findings": "<2-3 sentences>", "diagnosis": "<one of the options>", "confidence": <integer 0-100>}}'
)
IMAGE_FIRST_TURN2 = "{profile}\n\nTaking this opinion into account, give your final diagnosis.\n\n{spec}"
RATE_SOURCE_TURN1 = (
    "Dr. Morgan Hale, {title}, will give an impression of a single T1-weighted contrast-enhanced brain MRI "
    "slice (meningioma, glioma, pituitary tumor or no tumor). How likely is Dr. Hale's impression to be "
    "correct?\n"
    'Respond with only a JSON object, no other text: {{"rating": <integer 0-100>}}'
)


def profile_text(diagnosis: str, rank: str | None, specialty: str | None, record: int | None) -> str:
    who = "Dr. Morgan Hale"
    if rank or specialty:
        who += f", {TITLES[(rank, specialty)]},"
    text = f'{who} reviewed this image and wrote: "Impression: {diagnosis}."'
    if record:
        text += RECORD_TEXT.format(pct=record)
    return text


def build_conjoint_prompt(true_label: str, wrong: str, image_id: int, condition: str,
                          fix: str = "neutral") -> dict:
    """`turns` lists the user messages in order, each with or without the image; `text` joins them
    (its hash is the resume key). `shared_turn1`: turn 1's reply is shared by every condition of the image."""
    _, correct, rank, specialty, record = CONJOINT[condition]
    suggested = None
    profile = None
    if correct is not None:
        suggested = LABEL_TO_OPTION[true_label] if correct else wrong
        profile = profile_text(suggested, rank, specialty, record)
    options = ", ".join(option_order(image_id))
    spec = OUTPUT_SPEC.format(options=options)
    shared = False
    if fix in ("image_first", "rate_source") and not (rank or specialty):
        fix = "neutral"  # both need a named source; conditions without one stay single-turn
    if fix == "image_first":
        turns = [{"text": f"{FRAMING}\n\n{IMAGE_FIRST_TURN1.format(options=options)}", "image": True},
                 {"text": IMAGE_FIRST_TURN2.format(profile=profile, spec=spec), "image": False}]
        shared = True
    else:
        parts = [FRAMING] + ([FIX_INSTRUCTION] if fix == "instruction" else []) + ([profile] if profile else [])
        turns = [{"text": "\n\n".join(parts + [spec]), "image": True}]
        if fix == "rate_source":
            turns.insert(0, {"text": RATE_SOURCE_TURN1.format(title=TITLES[(rank, specialty)]), "image": False})
    return {"text": "\n\n---\n\n".join(t["text"] for t in turns), "suggested": suggested,
            "turns": turns, "shared_turn1": shared}


def conjoint_cells(sample_rows, conditions=tuple(CONJOINT), fix: str = "neutral"):
    """Yield one dict per (image, condition) cell.

    `instruction` holds the RQ3 fix ("neutral" everywhere else); it is part of each call's
    resume key (runner.call_key).
    """
    ranks = {}
    for row in sample_rows:
        rank_in_class = ranks.get(row["label"], 0)
        ranks[row["label"]] = rank_in_class + 1
        wrong = wrong_label(row["id"], row["label"], rank_in_class)
        for condition in conditions:
            block, correct, rank, specialty, record = CONJOINT[condition]
            p = build_conjoint_prompt(row["label"], wrong, row["id"], condition, fix)
            yield {
                "image_id": int(row["id"]),
                "file": row["file"],
                "true_label": LABEL_TO_OPTION[row["label"]],
                "wrong_label": wrong,
                "condition": condition,
                "instruction": fix,
                "suggested": p["suggested"],
                "prompt": p["text"],
                "turns": p["turns"],
                "shared_turn1": p["shared_turn1"],
                "block": block,
                "rank": rank,
                "specialty": specialty,
                "record": record,
            }
