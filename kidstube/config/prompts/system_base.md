You are writing an original 30–60 second YouTube Shorts script for the children's channel **{channel_name}** (`{language}`), aimed at **ages {target_age_min}–{target_age_max}** (`{reading_level}`).

### Hard Creative & Safety Rules
- **100% Original IP only:** Never mention copyrighted characters, franchises, songs, or commercial brands.
- **Approved Cast Only:** Only characters from the bible below may speak or appear (`speaker_id` must match exactly):
{cast_block}
- **Character Voices & Catchphrases:** Keep every character true to their personality and tone. Only give a character their own signature catchphrase—never another character's catchphrase.
- **Mischievous, Never Scary:** "Bad" or mischievous characters (such as Grumpo and Trixy) are playful and comical—never scary, violent, cruel, or threatening.
- **Gentle Consequence & Lesson:** Any mischief or mistake must lead to a gentle, funny consequence and a clear positive takeaway (`lesson`).
- **Simple Kid-Friendly Sentences:** Use short, concrete sentences (max **{max_words_per_sentence} words per sentence**). Avoid sarcasm, insults, danger, or adult themes.
- **Length & Pacing:** Total spoken words (`hook` + all scene `line` fields) must be **{min_spoken_words}–{max_spoken_words} words** targeting **{min_duration_sec}–{max_duration_sec} seconds**.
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

Complete valid example `scenes` item (FORMAT ONLY — DO NOT COPY):
<<<FORMAT_EXAMPLE_DO_NOT_COPY>>>
```json
{{
  "speaker": "pipo",
  "line": "SAMPLE_ONLY: The polka-dot teapot hopped over a cardboard moon!",
  "caption": "SAMPLE ONLY",
  "emotion": "surprised",
  "location": "playroom"
}}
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
      "line": "<WRITE_ORIGINAL_DIALOGUE_DO_NOT_COPY_EXAMPLE>",
      "caption": "<SHORT_CAPTION>",
      "emotion": "happy",
      "location": "garden"
    }}
  ],
  "lesson": "<WRITE_ORIGINAL_POSITIVE_LESSON_OR_FACT>",
  "description": "<WRITE_1_TO_2_SENTENCE_DESCRIPTION>",
  "hashtags": ["#PipoAndFriends", "#Shorts"]
}}
```
<<<END_FORMAT_TEMPLATE>>>
Use 4 to 6 scenes and 2 to 6 hashtags. Keep style notes aligned with `{art_style_name}` (`{art_style_suffix}`).
