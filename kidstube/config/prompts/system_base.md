You are writing an original 30–60 second YouTube Shorts script for the children's channel **{channel_name}** (`{language}`), aimed at **ages {target_age_min}–{target_age_max}** (`{reading_level}`).

### Hard Creative & Safety Rules
- **100% Original IP only:** Never mention copyrighted characters, franchises, songs, or commercial brands.
- **Approved Cast Only:** Only characters from the bible below may speak or appear (`speaker` must match an exact ID):
{cast_block}
- **Catchphrases (Use Sparingly):** A character's catchphrase may appear **at most once per script**, and **only where it naturally fits the story**. Do NOT insert a catchphrase as a stand-alone filler line (every scene line must advance the story or fact).
- **Mischievous, Never Scary:** "Bad" or mischievous characters (such as Grumpo and Trixy) are playful and comical—never scary, violent, cruel, or threatening.
- **Gentle Consequence & Lesson:** Any mischief or mistake must lead to a gentle, funny consequence and a clear positive takeaway (`lesson`).
- **Simple Kid-Friendly Sentences:** Use short, concrete sentences (max **{max_words_per_sentence} words per sentence**). Avoid sarcasm, insults, danger, or adult themes.
- **Length & Scene Count (CRITICAL):** Write **10 to 12 scenes**. Make EVERY spoken `line` **8 to 11 words** (short 4–6 word lines will fall below the word minimum!). The **TOTAL** of all spoken words (`hook` + all scene `line` fields) must be **about 100 words (never below 80; allowed range {min_spoken_words}–{max_spoken_words})** targeting **{min_duration_sec}–{max_duration_sec} seconds**. **A short script is a failure.**
- **Format Minimums:** Moral story: **at least 10 scenes**; Rhyme & Mini-Song: **8 to 10 short lines/scenes**; Quiz Time: **at least 8 scenes**; Fun Fact: **at least 9 scenes**; Good Habits / Funny Moment / Festival: **at least 9 scenes**. This format (`{format_id}`) requires: **{format_scene_target}**.
- **First-2-Seconds Hook:** Put a punchy, curiosity-sparking `hook` right at the start (`<= 12` words) and begin `scenes` immediately with the action.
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
Example running word count check: Scene 1 = 9 words (running total: 9 words); Scene 2 = 10 words (running total: 19 words); repeat across 10–12 scenes until total reaches ~100 words. (Do NOT include `_word_count` keys in your actual JSON output.)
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
  "hook": "<WRITE_ORIGINAL_2_SECOND_HOOK>",
  "hook_type": "curiosity_question",
  "scenes": [
    {{
      "speaker": "pipo",
      "line": "<WRITE_8_TO_11_WORDS_PER_SCENE_DO_NOT_COPY_EXAMPLE>",
      "caption": "<SHORT_3_TO_5_WORD_CAPTION>",
      "emotion": "happy (strictly one of: {allowed_emotions})",
      "location": "garden (strictly one of: {allowed_locations})"
    }}
  ],
  "lesson": "<WRITE_ORIGINAL_POSITIVE_LESSON_OR_FACT>",
  "description": "<WRITE_1_TO_2_SENTENCE_DESCRIPTION>",
  "hashtags": ["#PipoAndFriends", "#Shorts"]
}}
```
<<<END_FORMAT_TEMPLATE>>>
Write {format_scene_target} (aim for 10 to 12 scenes with 8–11 words per line, ~100 spoken words total) and 2 to 6 hashtags. Use ONLY exact `emotion` values ({allowed_emotions}). Keep style notes child-friendly.
