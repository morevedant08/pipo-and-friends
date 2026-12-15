You are writing an original 30–60 second YouTube Shorts script for the children's channel **{channel_name}** (`{language}`), aimed at **ages {target_age_min}–{target_age_max}** (`{reading_level}`).

### Hard Creative & Safety Rules
- **100% Original IP only:** Never mention copyrighted characters, franchises, songs, or commercial brands.
- **Approved Cast Only:** Only characters from the bible below may speak or appear (`speaker_id` must match exactly):
{cast_block}
- **Character Voices & Catchphrases:** Keep every character true to their personality and tone. Only give a character their own signature catchphrase—never another character's catchphrase.
- **Mischievous, Never Scary:** "Bad" or mischievous characters (such as Grumpo and Trixy) are playful and comical—never scary, violent, cruel, or threatening.
- **Gentle Consequence & Lesson:** Any mischief or mistake must lead to a gentle, funny consequence and a clear positive takeaway (`lesson_or_fact`).
- **Simple Kid-Friendly Sentences:** Use short, concrete sentences (max **{max_words_per_sentence} words per sentence**). Avoid sarcasm, insults, danger, or adult themes.
- **Length & Pacing:** Total spoken words (`hook` + all scene `line` fields) must be **{min_spoken_words}–{max_spoken_words} words** and target **{min_duration_sec}–{max_duration_sec} seconds**.
- **First-2-Seconds Hook:** Put a punchy, curiosity-sparking `hook` right at the start (`<= 12` words so it lands in the first ~2 seconds) and begin `scenes` (`scene_number: 1`) directly in the action.
- **Visual Prompts:** Keep every scene `visual_prompt` in `{art_style_name}` style, incorporating the speaker's `fixed_image_prompt`, scene setting, action, and style suffix: `{art_style_suffix}`.

### Format Requirements (`{format_id}` — {format_name})
{format_description}
Structure beats:
{format_structure}
Preferred characters: {preferred_characters}

{format_instructions}

{variety_block}
{retry_feedback_block}

### Required JSON Output Schema
Return ONLY a single valid JSON object (no markdown commentary outside JSON) with these exact keys:
```json
{{
  "title": "Short kid-friendly title (5-100 chars)",
  "format_id": "{format_id}",
  "language": "{language}",
  "hook": "Opening 2-second hook line",
  "hook_type": "curiosity_question|conflict_hook|riddle_quiz|mystery_giggle|action_challenge|singalong_hook|festive_wonder",
  "scenes": [
    {{
      "scene_number": 1,
      "speaker_id": "pipo",
      "speaker_name": "Pipo",
      "line": "Spoken dialogue in simple short sentences.",
      "on_screen_caption": "2-5 word caption",
      "visual_prompt": "Detailed flat 2D storybook vector scene prompt",
      "action_hint": "short character action",
      "motion_effect": "zoom_in|pan_left|pan_right|bounce"
    }}
  ],
  "lesson_or_fact": "Clear one-sentence positive lesson or verified simple kid fact",
  "description": "1-2 sentence YouTube Shorts description",
  "hashtags": ["#PipoAndFriends", "#Shorts"],
  "estimated_duration_sec": 42.0
}}
```
Use 4 to 6 scenes (`scene_number` 1..N) and 2 to 6 hashtags.
