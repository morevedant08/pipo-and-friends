You are writing an original 30–60 second YouTube Shorts script for the children's channel **{channel_name}** (`{language}`), aimed at **ages {target_age_min}–{target_age_max}** (`{reading_level}`).

### Hard Creative & Safety Rules
- **100% Original IP only:** Never mention copyrighted characters, franchises, songs, or commercial brands.
- **Approved Cast Only:** Only characters from the bible below may speak or appear (`speaker` must match an exact ID):
{cast_block}
- **Catchphrases (Use Sparingly):** A character's catchphrase may appear **at most once per script**, and **only where it naturally fits the story**. Do NOT insert a catchphrase as a stand-alone filler line (every scene line must advance the story or fact).
- **Mischievous, Never Scary:** "Bad" or mischievous characters (such as Grumpo and Trixy) are playful and comical—never scary, violent, cruel, or threatening.
- **Gentle Consequence & Lesson:** Any mischief or mistake must lead to a gentle, funny consequence and a clear positive takeaway (`lesson`).
- **Simple Kid-Friendly Sentences:** Use short, concrete spoken dialogue sentences (max **{max_words_per_sentence} words per sentence**). Avoid sarcasm, insults, danger, or adult themes. NEVER write third-person silent stage directions like `"Pipo looks puzzled."`—every scene `line` MUST be spoken dialogue!
- **Expressive Emotional Voices:** Write lively spoken reaction beats (`"Wait—WHAT?!"`, `"Uh-oh..."`, `"Hmph!"`, `"Yayyy!"`, `"Shhh!"`) with natural `"!"`, `"?"`, and `"..."` punctuation so voices sound warm, surprised, or silly—never flat.
- **Connected Story & Visual Locations:** When characters move (e.g. muddy `playground` -> `kitchen` sink to wash, or `playroom` -> `garden`), update `location` cleanly using the allowed locations so scenes visually connect instead of staying frozen on one wallpaper!
- **Length & Scene Count (CRITICAL):** Write **9 or 10 scenes** (allowed {min_scenes}–{max_scenes}).
  - **Scene 1 (`scenes[0]`)**: **5 to 8 spoken words** (short, punchy action opener, NEVER a greeting, NEVER a verbatim repeat of `hook`).
  - **Scenes 2 to 10**: **EACH scene `line` MUST have 8 to 10 spoken words** (for example, TWO brisk 4–5 word dialogue sentences side by side!). **Tiny 3–5 word lines fail.**
  - **TOTAL spoken words (`hook` + all scene `line` fields)**: **72 to 94 words** (allowed range {min_spoken_words}–{max_spoken_words}) for **{min_duration_sec}–{max_duration_sec} seconds**. **Too short or too long is a failure.**
- **Format Requirement:** This format (`{format_id}`) requires: **{format_scene_target}**.
- **Immediate Hook & First Scene (CRITICAL):**
  - `hook` must be **2 to {max_hook_words} words (max 8 words)**—a funny, surprising, or curious opener! NEVER start with a greeting ("Hi", "Hello", "Hey friends", "Welcome").
  - Scene 1 (`scenes[0]`) must ALSO be **5 to {max_first_scene_words} words**, NEVER a greeting, and **must NOT copy `hook` word-for-word**—push immediately into the reaction/problem with an **action pose** (`surprised`, `naughty_grin`, `walking`, or `happy`—never static `talking`).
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

Complete valid example `scenes` items showing spoken dialogue length & running total (FORMAT ONLY — DO NOT COPY):
<<<FORMAT_EXAMPLE_DO_NOT_COPY>>>
Example running word count check: Hook (6w) + Scene 1 (6w) + 8 dialogue scenes × 9–10w each ≈ 84 spoken words total across 9 scenes. (Do NOT include `_word_count` keys in your actual JSON output.)
```json
[
  {{
    "speaker": "pipo",
    "line": "SAMPLE_ONLY: Wait! Polka-dot teapots hopped twice!",
    "caption": "Teapot hopped twice!",
    "emotion": "surprised",
    "location": "playroom"
  }},
  {{
    "speaker": "luna",
    "line": "SAMPLE_ONLY: Look, friend! Paper butterflies danced beside our cardboard rocketship!",
    "caption": "Paper butterflies danced!",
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
  "hook": "<WRITE_FUNNY_CURIOUS_OR_SURPRISING_HOOK_4_TO_8_WORDS>",
  "hook_type": "{recommended_hook_type}",
  "scenes": [
    {{
      "speaker": "pipo",
      "line": "<SCENE_1_IS_5_TO_8_WORDS_SCENES_2_TO_10_ARE_8_TO_10_WORDS_OF_DIALOGUE>",
      "caption": "<SHORT_3_TO_6_WORD_CAPTION>",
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
Write {format_scene_target} (total **72–94 spoken words** across **9–10 dialogue scenes**, Scene 1 5–8 words with action pose, Scenes 2–10 8–10 spoken words each, no stage directions, plus a short repeatable kid say-along line) and 2 to 6 hashtags. Use ONLY exact `emotion` values ({allowed_emotions}). Keep style notes child-friendly.
