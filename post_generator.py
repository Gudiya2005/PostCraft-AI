from llm_helper import llm
from few_shot import FewShotPosts
import re

few_shot = FewShotPosts()

STYLE_RUBRICS = {
    "Casual": "Short, friendly sentences. Light emojis (1 per 2–3 lines). Conversational.",
    "Professional": "Crisp, no slang. Clear value and CTA. Max 1 emoji.",
    "Inspirational": "Empathetic tone, one vivid line, uplifting CTA.",
    "Witty": "One witty line max; respectful; avoid overusing emojis."
}

TONE_RULES = {
    "Professional": "Crisp, neutral, confident. Avoid slang and filler. Focus on clarity and outcomes.",
    "Casual": "Warm, friendly, simple sentences. Light contractions; approachable voice.",
    "Friendly": "Supportive, welcoming, personable. Encourage connection.",
    "Conversational": "Peer‑to‑peer, natural flow. Short questions and nudges.",
    "Humorous": "Light humor only; never snarky. One witty line max.",
    "Witty": "One clever turn of phrase; keep it tasteful and on‑topic.",
    "Authoritative": "Direct, certain, ‘do/don’t’ framing. Back claims with reasons.",
    "Sarcastic": "Use very sparingly and clearly playful; avoid negativity toward people.",
    "Emotional": "Heart‑led language, feelings-first, authentic and sincere.",
    "Empathetic": "Validate feelings, gentle guidance, respectful of context.",
    "Inspirational": "Uplifting, future‑focused. One vivid image or line.",
    "Motivational": "Action‑oriented energy; clear next step.",
    "Storytelling": "Open with a moment; show→change→lesson structure.",
    "Creative": "Fresh imagery, novel phrasing, avoid clichés.",
    "Engaging": "Hook early, reflective prompts, brisk pace.",
    "Educational/How-to": "2–4 concrete tips or steps; practical and clear.",
    "Data-driven": "Lead with a stat/trend; insight + implication + action.",
    "Minimalist": "Lean, uncluttered. Short lines, only essentials.",
    "Bold/Opinionated": "Strong stance with 1–2 reasons; no fence‑sitting.",
    "Community-first": "We/our voice; celebrate people and shared wins.",
    "Playful": "Bouncy tone, tasteful emojis; never overdo it.",
}

def get_length_str(length):
    if length == "Short":
        return "1 to 5 lines"
    if length == "Medium":
        return "6 to 10 lines"
    if length == "Long":
        return "11 to 15 lines"

def _hashtag_topic(tag: str, guidance: str | None, brief_only: bool) -> str:
    if brief_only and (guidance or "").strip():
        return (guidance.strip()[:200]).replace("\n", " ")
    return tag

def _emoji_rule(level: str) -> str:
    if level == "none":
        return "Do not use any emojis."
    if level == "light":
        return "Use at most 1 emoji per 2–3 lines; only where they add clarity."
    return "Use emojis generously but tastefully (about 1–2 per paragraph, up to ~5 total). Keep them relevant."

def _cta_rule(want_cta: bool) -> str:
    return ("Add a short CTA only if it feels natural; otherwise end with a crisp concluding line. Never end with a question."
            if want_cta else
            "Do not add a CTA or question; end with a crisp concluding line.")

def _english_only_fix(text: str) -> str:
    if not isinstance(text, str):
        return text
    has_devanagari = any('\u0900' <= ch <= '\u097F' for ch in text)
    common_hinglish = any(w in text.lower() for w in ["hai", "nahi", "kya", "kaise", "karna", "bhi", "mein"])
    if has_devanagari or common_hinglish:
        resp = llm.invoke(
            "Rewrite to English only. Keep meaning, tone, and approximate length. Remove all Hindi/Hinglish.\n\n" + text
        )
        return getattr(resp, "content", resp)
    return text

# NEW: Generic smoothing to avoid awkward Hinglish like "Cherish kar rahe hain each and every moment"
def _smooth_hinglish(text: str) -> str:
    """
    Light rewrite to avoid awkward mid-phrase code-switching like
    'Cherish kar rahe hain each and every moment'. Keeps Hinglish, keeps meaning/length.
    """
    if not isinstance(text, str):
        return text
    lower = text.lower()
    patterns = [
        r"\b(cherish|celebrate|appreciate|admire|acknowledge|recognize)\s+kar\s+rahe\s+hain\b",
        r"\b(learn|explore|build|grow|network)\s+kar\s+rahe\s+hain\b",
        r"\b(thank|congratulate|appreciate)\s+kar(na|te| rahe hain)\b",
        r"\b\w+\s+kar\s+rahe\s+hain\s+each and every\b",
    ]
    if any(re.search(p, lower) for p in patterns):
        prompt = (
            "Rewrite the post to smooth Hinglish. Keep English as the base with short Hindi phrases (Latin script). "
            "Do not split fixed English verb phrases with Hindi; finish the English clause, then add a Hindi punchline or separate clause. "
            "Preserve meaning, tone, and similar length.\n\n" + text
        )
        resp = llm.invoke(prompt)
        return getattr(resp, "content", resp)
    return text

def _build_core_prompt(length, language, topic, guidance, style, brief_only,
                       want_cta, emoji_level, add_hashtags, tone=None):
    length_str = get_length_str(length)

    # Lean base, minimal constraints
    p = f"""
Generate a LinkedIn post using the below information. No preamble.

1) Topic: {topic}
2) Length: {length_str}
3) Language: {language}
"""

    # Tighter, natural Hinglish guidance
    if language == "Hinglish":
        p += (
            "Hinglish style: Keep English as the base. Add short, natural Hindi phrases (Latin script) only where they add emotion or punch. "
            "Avoid splitting English verb phrases with Hindi; complete the English clause, then add a Hindi punchline or separate clause. "
            "Prefer consistent verb framing—do not split a single verb phrase across English and Hindi.\n"
            "Mix constraint: Keep at least 70% of lines in English; use 1–3 short Hindi inserts total."
            "\n"
        )
    else:
        p += "If Language is English, do not mix Hindi or Hinglish.\n"


    if style:
        p += f"\nStyle: {STYLE_RUBRICS.get(style, '')}\n"

    if guidance:
        p += f"\nUser guidance: {guidance}\n"

    if tone:
        p += f"\nTone: {tone}. {TONE_RULES.get(tone, '')}\n"

    # Emoji / CTA / Hashtag rules
    p += f"\nEmojis: {_emoji_rule(emoji_level)}\n"
    p += f"Ending: {_cta_rule(want_cta)}\n"
    p += ("Hashtags: Append 3–5 relevant LinkedIn hashtags at the end (space-separated)."
          if add_hashtags else
          "Hashtags: Do not add hashtags.") + "\n"

    return p

def get_prompt(length, language, tag, style=None, guidance=None, brief_only=False,
               influencer=None, want_cta=False, emoji_level="normal", add_hashtags=True, tone=None):
    # When ignoring examples, base the topic on the guidance so hashtags align
    topic_for_prompt = _hashtag_topic(tag, guidance, brief_only)
    prompt = _build_core_prompt(length, language, topic_for_prompt, guidance, style,
                                brief_only, want_cta, emoji_level, add_hashtags, tone=tone)

    # Few-shot examples only when NOT brief-only
    if not brief_only:
        examples = few_shot.get_filtered_posts(length, language, tag)
        if len(examples) > 0:
            prompt += "\nUse the writing style as per the following examples."
            for i, post in enumerate(examples[:2]):
                prompt += f"\n\nExample {i+1}:\n\n{post['text']}"

    return prompt

def generate_post(length, language, tag, style=None, guidance=None, brief_only=False,
                  influencer=None, want_cta=False, emoji_level="normal", add_hashtags=True, tone=None):
    prompt = get_prompt(length, language, tag, style, guidance, brief_only, influencer,
                        want_cta=want_cta, emoji_level=emoji_level, add_hashtags=add_hashtags, tone=tone)
    response = llm.invoke(prompt)
    out = getattr(response, "content", response)

    if language == "English":
        out = _english_only_fix(out)
    elif language == "Hinglish":
        out = _smooth_hinglish(out)

    return out

if __name__ == "__main__":
    print(generate_post("Medium", "Hinglish", "Mental Health"))
