You are writing an original 30–60 second YouTube Shorts script for the children's channel **{channel_name}** (`{language}`), aimed at **ages {target_age_min}–{target_age_max}** (`{reading_level}`).

### Hard Creative & Safety Rules
- **100% Original IP only:** Never mention copyrighted characters, franchises, songs, or commercial brands.
- **Approved Cast Only:** Only characters from the bible below may speak or appear (`speaker` must match an exact ID):
{cast_block}
- **Catchphrases (Use Sparingly):** A character's catchphrase may appear **at most once per script**, and **only where it naturally fits the story**. Do NOT insert a catchphrase as a stand-alone filler line (every scene line must advance the story or fact).
- **Mischievous, Never Scary:** "Bad" or mischievous characters (such as Grumpo and Trixy) are playful and comical—never scary, violent, cruel, or threatening.
- **Gentle Consequence & Lesson:** Any mischief or mistake must lead to a gentle, funny consequence and a clear positive takeaway (`lesson`).
- **Simple Kid-Friendly Sentences:** Use short, concrete sentences (max **{max_words_per_sentence} words per sentence**). Avoid sarcasm, insults, danger, or adult themes.
- **Length & Scene Count (CRITICAL):** Write **{min_scenes} to {max_scenes} scenes**. Each spoken scene `line` has **5 to 10 words** (aim 7–9 words). The **TOTAL** of all spoken words (`hook` + all scene `line` fields) must be **70 to 95 spoken words** (allowed range {min_spoken_words}–{max_spoken_words}) for **{min_duration_sec}–{max_duration_sec} seconds** (~30–40s speech). **Too short or too long is a failure.**
- **Format Requirement:** This format (`{format_id}`) requires: **{format_scene_target}**.
- **Immediate Hook & First Scene (CRITICAL):**
  - `hook` must be **2 to {max_hook_words} words (max 8 words)**—a funny, surprising, or curious opener! NEVER start with a greeting ("Hi", "Hello", "Hey friends", "Welcome").
  - Scene 1 (`scenes[0]`) must ALSO be **short (max {max_first_scene_words} words)**, NEVER a greeting, and use an **immediate action pose** (`surprised`, `naughty_grin`, `walking`, or `happy`—never static `talking`).
- **6 Mandatory Story Beats:** Every Short MUST include: (1) punchy curiosity/surprise/funny hook, (2) a small clear problem, (3) one funny lighthearted moment, (4) one character catchphrase used **once** where it fits, (5) a gentle resolution, and (6) one short, joyful **repeatable line kids can say along** near the end.
- **Story Only (No Render Instructions):** Write only story fields (`speaker`, `line`, `caption`, `emotion`, `location`). Do NOT output `motion_effect`, `scale`, `position`, `flip`, or `transition`—rendering assigns those automatically.

### Allowed Enumerated Story Values
- `speaker`: {allowed_speakers}
- `emotion`: {allowed_emotions}
- `location`: {allowed_locations}
- `hook_type`: {allowed_hook_types}

### Format Requirements (`{format_id}` — {format_name})
{format_description}
Structure beats:
{format_structure}
Preferred characters: {preferred_characters}

{format_instructions}

{variety_block}
{retry_feedback_block}

### Required JSON Output Schema
Return ONLY a single valid JSON object (no commentary outside the JSON).

Complete valid example `scenes` items showing word count per scene & running total (FORMAT ONLY — DO NOT COPY):
<<<FORMAT_EXAMPLE_DO_NOT_COPY>>>
Example running word count check: Hook = 5 words + 9 scenes × 8–9 words ≈ 80 spoken words total (targeting 70–95 words across 8–10 scenes of 5–10 words). (Do NOT include `_word_count` keys in your actual JSON output.)
```json
[
  {{
    "speaker": "pipo",
    "line": "SAMPLE_ONLY: The polka-dot teapot hopped over a cardboard moon!",
    "caption": "SAMPLE ONLY",
    "emotion": "surprised",
    "location": "playroom"
  }},
  {{
    "speaker": "luna",
    "line": "SAMPLE_ONLY: Blue paper butterflies danced beside our cardboard rocketship!",
    "caption": "SAMPLE ONLY",
    "emotion": "happy",
    "location": "playroom"
  }}
]
```
<<<END_FORMAT_EXAMPLE>>>

Full JSON schema template (replace every placeholder with original topic content):
<<<FORMAT_TEMPLATE_DO_NOT_COPY>>>
```json
{{
  "title": "<WRITE_ORIGINAL_TITLE_5_TO_100_CHARS>",
  "format_id": "{format_id}",
  "language": "{language}",
  "hook": "<WRITE_FUNNY_CURIOUS_OR_SURPRISING_HOOK_MAX_8_WORDS>",
  "hook_type": "curiosity_question",
  "scenes": [
    {{
      "speaker": "pipo",
      "line": "<WRITE_5_TO_10_WORDS_PER_SCENE_DO_NOT_COPY_EXAMPLE>",
      "caption": "<SHORT_1_TO_3_WORD_CAPTION>",
      "emotion": "surprised (strictly one of: {allowed_emotions})",
      "location": "garden (strictly one of: {allowed_locations})"
    }}
  ],
  "lesson": "<WRITE_ORIGINAL_POSITIVE_LESSON_OR_FACT>",
  "description": "<WRITE_1_TO_2_SENTENCE_DESCRIPTION>",
  "hashtags": ["#PipoAndFriends", "#Shorts"]
}}
```
<<<END_FORMAT_TEMPLATE>>>
Write {format_scene_target} (8 to 10 scenes of 5–10 words per line, 70–95 spoken words total, hook <= 8 words & Scene 1 <= 8 words with action pose, plus a short repeatable kid say-along line) and 2 to 6 hashtags. Use ONLY exact `emotion` values ({allowed_emotions}). Keep style notes child-friendly.
