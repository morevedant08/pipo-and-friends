"""Mock LLM provider generating 100% original Pipo & Friends scripts locally."""

from __future__ import annotations

import re

from app.core.logging import get_logger
from app.providers._mock_test_variants import TEST_MOCK_VARIANTS, build_variant_draft
from app.providers.base import LLMProvider
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import SafetyJudgeVerdict, SceneLine, ScriptDraft, TopicCandidate

logger = get_logger(__name__)


class MockLLMProvider(LLMProvider):
    """Zero-cost deterministic mock LLM pulling strictly from the character bible."""

    @property
    def provider_name(self) -> str:
        return "mock_llm"

    def extract_theme(self, raw_trend_text: str) -> str:
        cleaned = " ".join(raw_trend_text.strip().split())
        return f"Original playful lesson inspired by: {cleaned[:80]}"

    def generate_script(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        audience: AudienceSettings,
        language: str = "en",
        feedback: str | None = None,
    ) -> tuple[ScriptDraft, str]:
        char_summaries = "; ".join(
            f"{c.name} ({c.role}; catchphrase: {c.catchphrase})" for c in bible.characters
        )
        prompt_used = (
            f"[MOCK PROMPT] Channel={bible.channel_name} | Language={language} | "
            f"Ages={audience.target_age_min}-{audience.target_age_max} "
            f"({audience.reading_level}) | Format={format_cfg.id} | "
            f"Topic={topic.title} ({topic.theme}) | Cast=[{char_summaries}]"
        )
        if feedback:
            prompt_used += f" | RetryFeedback={feedback}"

        variant_idx = 0
        raw_variant = topic.metadata.get("mock_variant") if topic.metadata else None
        if isinstance(raw_variant, int):
            variant_idx = raw_variant % 3
        if feedback:
            lowered_fb = feedback.lower()
            if (
                "similarity" in lowered_fb
                or "hook_type" in lowered_fb
                or "hook diversity" in lowered_fb
            ):
                variant_idx = (variant_idx + 1) % 3
                if "attempt 2" in lowered_fb:
                    variant_idx = (variant_idx + 1) % 3

        draft = self._build_script_for_format(
            topic, format_cfg, bible, language, variant_index=variant_idx
        )
        avoid_raw = topic.metadata.get("avoid_hook_types") if topic.metadata else None
        if isinstance(avoid_raw, (list, tuple, set)):
            avoid_set = {str(h) for h in avoid_raw}
            if draft.hook_type in avoid_set:
                hint = topic.metadata.get("hook_type_hint") if topic.metadata else None
                if isinstance(hint, str) and hint not in avoid_set:
                    draft = draft.model_copy(update={"hook_type": hint})
        logger.info(
            "MockLLMProvider generated script '%s' (%d words, %.1fs est, variant=%d)",
            draft.title,
            draft.spoken_word_count,
            draft.estimated_duration_sec,
            variant_idx,
        )
        return draft, prompt_used

    def judge_script_safety(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        audience: AudienceSettings,
        judge_prompt: str,
    ) -> SafetyJudgeVerdict:
        """Deterministic rule-assisted mock safety judge for offline tests."""
        text = " ".join(
            [script.title, script.hook, script.lesson_or_fact, script.description]
            + [s.line for s in script.scenes]
        ).lower()
        unsafe_cues = (
            "scary",
            "nightmare",
            "horror",
            "kill",
            "murder",
            "blood",
            "weapon",
            "coca-cola",
            "peppa pig",
            "paw patrol",
            "mickey mouse",
        )
        hits = [cue for cue in unsafe_cues if re.search(rf"\b{re.escape(cue)}\b", text)]
        if hits:
            return SafetyJudgeVerdict(
                verdict="fail",
                reasons=[f"Mock safety judge detected unsafe/blocked term: {', '.join(hits)}"],
            )
        uncertain_claims: list[str] = []
        if script.format_id in {"fun_fact", "quiz_time"}:
            for pattern in (r"\b\d+\s*(?:%|percent|million|billion|years|miles)\b", r"\balways\b"):
                for m in re.finditer(pattern, text):
                    uncertain_claims.append(m.group(0))
        if uncertain_claims:
            return SafetyJudgeVerdict(
                verdict="flag",
                reasons=["Mock safety judge flagged quantitative or absolute factual claim."],
                uncertain_factual_claims=uncertain_claims,
            )
        return SafetyJudgeVerdict(verdict="pass")

    def _scene(
        self,
        scene_number: int,
        char_id: str,
        bible: CharacterBible,
        line: str,
        caption: str,
        emotion: str,
        location: str,
        action: str,
        motion: str,
    ) -> SceneLine:
        char = bible.get_character(char_id)
        visual_prompt = (
            f"{char.fixed_image_prompt}, {emotion} in {location}, {action}, "
            f"{bible.art_style.prompt_suffix}"
        )
        return SceneLine(
            scene_number=scene_number,
            speaker_id=char.id,
            speaker_name=char.name,
            line=line,
            on_screen_caption=caption,
            emotion=emotion,
            location=location,
            visual_prompt=visual_prompt,
            action_hint=action,
            motion_effect=motion,  # type: ignore[arg-type]
        )

    def _build_script_for_format(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        language: str,
        variant_index: int = 0,
    ) -> ScriptDraft:
        fmt_id = format_cfg.id
        if variant_index > 0:
            extra_variants = TEST_MOCK_VARIANTS.get(fmt_id, ())
            if extra_variants:
                spec = extra_variants[(variant_index - 1) % len(extra_variants)]
                return build_variant_draft(spec, format_id=fmt_id, language=language, bible=bible)

        if fmt_id == "fun_fact":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Wait! Why do stars wink right back?",
                hook_type="curiosity_question",
                scenes=[
                    self._scene(
                        1, "pipo", bible,
                        "That bright star just blinked at us!",
                        "Star blinked!", "surprised", "night_sky",
                        "pointing upward excitedly at starry sky", "zoom_in",
                    ),
                    self._scene(
                        2, "bobo", bible,
                        "Oopsie! Did a cloud tickle the tiny star?",
                        "Cloud tickle star?", "surprised", "night_sky",
                        "squinting gently up at sky", "pan_left",
                    ),
                    self._scene(
                        3, "luna", bible,
                        "Fun fact time! Stars always shine steady bright.",
                        "Stars shine steady!", "talking", "night_sky",
                        "pointing warmly toward steady light", "bounce",
                    ),
                    self._scene(
                        4, "pipo", bible,
                        "Wait! Then why does its light wiggle so fast?",
                        "Why does light wiggle?", "talking", "night_sky",
                        "tilting furry fox ears curiously", "pan_right",
                    ),
                    self._scene(
                        5, "luna", bible,
                        "Breezy warm and cool air bends the starlight.",
                        "Air bends starlight!", "talking", "night_sky",
                        "tracing gentle wind wave with paw", "zoom_in",
                    ),
                    self._scene(
                        6, "bobo", bible,
                        "Haha! The wind makes stars do a silly wiggle dance!",
                        "Wind dance stars!", "happy", "night_sky",
                        "doing goofy hippo wiggle giggle", "pan_left",
                    ),
                    self._scene(
                        7, "luna", bible,
                        "Yes! Steady stars shimmer safely high above Earth.",
                        "Steady stars shimmer!", "happy", "night_sky",
                        "smiling calmly beside friends", "bounce",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Breeze makes stars twinkle bright!",
                        "Breeze makes stars twinkle!", "happy", "night_sky",
                        "cheering cheerfully at the camera", "pan_right",
                    ),
                ],
                lesson_or_fact=(
                    "Stars shine steady, and moving air around Earth makes them appear to twinkle."
                ),
                description=(
                    "Pipo and Bobo wonder why stars blink at night, and Luna explains how Earth's "
                    "air bends starlight! Original kids' Short from Pipo & Friends."
                ),
                hashtags=["#PipoAndFriends", "#KidsScience", "#FunFactsForKids", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        if fmt_id == "quiz_time":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Which animal hangs upside down to snooze?",
                hook_type="riddle_quiz",
                scenes=[
                    self._scene(
                        1, "professor_hoot", bible,
                        "Bat, frog, or yellow duck? Shout fast!",
                        "Bat, frog, duck?", "surprised", "classroom",
                        "holding up three big picture cards", "zoom_in",
                    ),
                    self._scene(
                        2, "bobo", bible,
                        "Oopsie! Maybe a fluffy duck sleeps hanging from trees?",
                        "Duck on a branch?", "naughty_grin", "classroom",
                        "imagining funny duck pose while giggling", "bounce",
                    ),
                    self._scene(
                        3, "pipo", bible,
                        "Haha, Bobo! Ducks splash, frogs hop on lily pads.",
                        "Ducks splash, frogs hop!", "happy", "garden",
                        "smiling beside pond doodle card", "pan_left",
                    ),
                    self._scene(
                        4, "professor_hoot", bible,
                        "Now count fast! Three, two, one, guess!",
                        "Three, two, one!", "talking", "classroom",
                        "counting briskly with brown wing", "pan_right",
                    ),
                    self._scene(
                        5, "luna", bible,
                        "Fun fact time! Tiny sleepy bats hang upside down!",
                        "Bats hang upside down!", "happy", "night_sky",
                        "pointing kindly to starry branch", "zoom_in",
                    ),
                    self._scene(
                        6, "bobo", bible,
                        "Whoa! They stay tucked up high like cozy berries!",
                        "Tucked up high!", "surprised", "night_sky",
                        "nodding with round amazed eyes", "pan_left",
                    ),
                    self._scene(
                        7, "professor_hoot", bible,
                        "Hoo-hoo! Can you guess how fast you learn?",
                        "Great guessing!", "happy", "classroom",
                        "adjusting round glasses warmly", "bounce",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Sleepy bats hang tight tonight!",
                        "Bats hang tight!", "happy", "classroom",
                        "cheering cheerfully with raised paws", "pan_right",
                    ),
                ],
                lesson_or_fact="Bats hang upside down safely high up to rest and glide cleanly.",
                description=(
                    "Play a quick animal quiz with Professor Hoot, Pipo, Bobo, and Luna! "
                    "Educational Shorts for ages 4-7."
                ),
                hashtags=["#PipoAndFriends", "#KidsQuiz", "#AnimalFacts", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        if fmt_id == "funny_moment":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Who ate all our yummy blueberry cookies?",
                hook_type="mystery_giggle",
                scenes=[
                    self._scene(
                        1, "bobo", bible,
                        "Wait! Every sweet cookie vanished right now!",
                        "Cookies vanished!", "surprised", "kitchen",
                        "peeking wide-eyed into empty jar", "zoom_in",
                    ),
                    self._scene(
                        2, "trixy", bible,
                        "Wasn't me... maybe a hungry breeze ate them all!",
                        "Hungry breeze?", "naughty_grin", "kitchen",
                        "hiding paws shyly behind striped tail", "pan_left",
                    ),
                    self._scene(
                        3, "pipo", bible,
                        "Ooh! Blue crumbs go straight to your nose!",
                        "Blue crumbs on nose!", "surprised", "kitchen",
                        "following trail of blue cookie crumbs", "bounce",
                    ),
                    self._scene(
                        4, "bobo", bible,
                        "Haha! Even your fuzzy raccoon whiskers turned bright blue!",
                        "Blue whiskers giggle!", "happy", "kitchen",
                        "giggling warmly at blue smudge", "pan_right",
                    ),
                    self._scene(
                        5, "trixy", bible,
                        "Okay, it was me! Sorry I nibbled without asking.",
                        "Sorry I nibbled!", "sad", "kitchen",
                        "offering sweet honest apology bow", "zoom_in",
                    ),
                    self._scene(
                        6, "luna", bible,
                        "Telling the truth right away fixes goofy snack mistakes!",
                        "Truth fixes mistakes!", "talking", "kitchen",
                        "smiling gently with mixing spoons", "pan_left",
                    ),
                    self._scene(
                        7, "bobo", bible,
                        "Let's wash whiskers and bake a warm batch together!",
                        "Bake together!", "happy", "kitchen",
                        "passing pastel mixing bowl cheerfully", "bounce",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Always tell the truth, friend!",
                        "Tell the truth!", "happy", "kitchen",
                        "clapping paws beside cookie tray", "pan_right",
                    ),
                ],
                lesson_or_fact=(
                    "Telling the truth right away builds trust and fixes mistakes with friends."
                ),
                description=(
                    "Trixy tells a silly cookie fib until bright blue crumbs give her away! "
                    "Honesty Shorts from Pipo & Friends."
                ),
                hashtags=["#PipoAndFriends", "#HonestyForKids", "#KidsStories", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        if fmt_id == "good_habits":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Wait! Muddy paws cannot grab shiny apples!",
                hook_type="action_challenge",
                scenes=[
                    self._scene(
                        1, "bobo", bible,
                        "Look at my super muddy garden paws!",
                        "Muddy paws!", "surprised", "garden",
                        "holding up big mud-speckled paws", "zoom_in",
                    ),
                    self._scene(
                        2, "grumpo", bible,
                        "Mine! Hey, that mud splatter tickled my nose!",
                        "Mud tickled nose!", "naughty_grin", "garden",
                        "wiping tiny mud spot with funny frown", "bounce",
                    ),
                    self._scene(
                        3, "pipo", bible,
                        "Ooh, let's find out how fast bubbles clean paws!",
                        "Bubble race time!", "happy", "kitchen",
                        "pumping fluffy soap bubbles into sink", "pan_left",
                    ),
                    self._scene(
                        4, "bobo", bible,
                        "Haha! Now I wear a giant white bubble beard!",
                        "Giant bubble beard!", "happy", "kitchen",
                        "giggling with soapy foam beard", "pan_right",
                    ),
                    self._scene(
                        5, "luna", bible,
                        "Scrub palms, backs, and thumbs for twenty happy seconds.",
                        "Scrub twenty seconds!", "talking", "kitchen",
                        "guiding gentle soapy circles", "zoom_in",
                    ),
                    self._scene(
                        6, "grumpo", bible,
                        "Whoa! Soap bubbles washed all tiny germs right away!",
                        "Germs washed away!", "happy", "kitchen",
                        "admiring shiny clean teal paws", "pan_left",
                    ),
                    self._scene(
                        7, "bobo", bible,
                        "Clean water rinse and pat dry with our towel.",
                        "Rinse and pat dry!", "walking", "kitchen",
                        "drying clean hippo paws happily", "bounce",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Soap and scrub, clean paws win!",
                        "Soap, scrub, clean paws!", "happy", "kitchen",
                        "sharing crisp apples together", "pan_right",
                    ),
                ],
                lesson_or_fact=(
                    "Washing hands with soap for twenty seconds washes away germs before snacks."
                ),
                description=(
                    "Bobo, Pipo, and Grumpo turn washing muddy paws into bubbly fun! "
                    "Healthy habits Shorts for kids."
                ),
                hashtags=["#PipoAndFriends", "#GoodHabits", "#KidsLearning", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        if fmt_id == "rhyme_song":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Clap twice! Can kindness rhyme wake sleepy toys?",
                hook_type="singalong_hook",
                scenes=[
                    self._scene(
                        1, "pipo", bible,
                        "Clap two paws and wake the sun!",
                        "Wake the sun!", "happy", "garden",
                        "clapping rhythmically on daisy hill", "bounce",
                    ),
                    self._scene(
                        2, "grumpo", bible,
                        "Wait! My toy cart got stuck in mud!",
                        "Cart stuck in mud!", "sad", "garden",
                        "tugging tiny red toy cart", "pan_left",
                    ),
                    self._scene(
                        3, "bobo", bible,
                        "Oopsie! One gentle push flipped my puddle hat!",
                        "Flipped hat giggle!", "happy", "garden",
                        "laughing gently with floppy sunhat", "pan_right",
                    ),
                    self._scene(
                        4, "luna", bible,
                        "Two warm words like please and thank you brightens days.",
                        "Please and thank you!", "talking", "garden",
                        "helping push cart together smoothly", "zoom_in",
                    ),
                    self._scene(
                        5, "grumpo", bible,
                        "Mine turns to ours when kind paws push free!",
                        "Mine turns to ours!", "happy", "garden",
                        "smiling as toy cart rolls clear", "pan_left",
                    ),
                    self._scene(
                        6, "pipo", bible,
                        "Ooh, let's find out how sweet three smiles shine!",
                        "Three smiles shine!", "walking", "garden",
                        "marching playfully down sunny path", "bounce",
                    ),
                    self._scene(
                        7, "luna", bible,
                        "Four soft hops bring friends together every day.",
                        "Hop together daily!", "happy", "garden",
                        "doing cheerful bunny beat hop", "pan_right",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Clap, smile, share all day!",
                        "Clap, smile, share!", "happy", "garden",
                        "cheering loudly with rainbow notes", "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Polite words and lending a helping paw make playtime joyful for everyone."
                ),
                description=(
                    "Sing along with Pipo, Luna, Bobo, and Grumpo in this upbeat kindness rhyme! "
                    "Original kids' Short."
                ),
                hashtags=["#PipoAndFriends", "#KidsRhyme", "#KindnessSong", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        if fmt_id == "festival_seasonal":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Who lit all these floating rainbow lanterns?",
                hook_type="festive_wonder",
                scenes=[
                    self._scene(
                        1, "luna", bible,
                        "Glowing paper lanterns fill our whole warm yard!",
                        "Lanterns fill the yard!", "surprised", "festive_courtyard",
                        "gazing happily at glowing paper lanterns", "zoom_in",
                    ),
                    self._scene(
                        2, "bobo", bible,
                        "Oopsie! My lantern bow got tangled round my ears!",
                        "Bow on ears giggle!", "naughty_grin", "festive_courtyard",
                        "blushing playfully with ribbon loop", "bounce",
                    ),
                    self._scene(
                        3, "grumpo", bible,
                        "Haha! Wait, you look like a giant gift box!",
                        "Gift box hippo!", "happy", "festive_courtyard",
                        "giggling kindly while helping untangle bow", "pan_left",
                    ),
                    self._scene(
                        4, "pipo", bible,
                        "Ooh, let's find out! Hold this warm gold corner.",
                        "Hold warm corner!", "talking", "festive_courtyard",
                        "tying neat satin ribbon neatly", "pan_right",
                    ),
                    self._scene(
                        5, "grumpo", bible,
                        "Mine looks bright, and yours shines brighter beside it!",
                        "Brighter side by side!", "happy", "festive_courtyard",
                        "hanging teal lantern next to gold lantern", "zoom_in",
                    ),
                    self._scene(
                        6, "luna", bible,
                        "Lantern festivals celebrate gratitude, kind neighbours, and cozy light.",
                        "Celebrate cozy light!", "talking", "festive_courtyard",
                        "pointing proudly to twinkling garland", "pan_left",
                    ),
                    self._scene(
                        7, "bobo", bible,
                        "Now our courtyard sparkles warmer for every friend here!",
                        "Courtyard sparkles bright!", "happy", "festive_courtyard",
                        "smiling brightly beneath rainbow string", "bounce",
                    ),
                    self._scene(
                        8, "pipo", bible,
                        "Say it together! Share warm light with friends!",
                        "Share warm light!", "happy", "festive_courtyard",
                        "waving cheerfully under lanterns", "pan_right",
                    ),
                ],
                lesson_or_fact=(
                    "Festivals celebrate kindness, teamwork, and sharing warm light with friends."
                ),
                description=(
                    f"{topic.theme}. Celebrate together with Pipo & Friends in a warm "
                    "seasonal Short!"
                ),
                hashtags=["#PipoAndFriends", "#KidsFestival", "#KindnessCounts", "#Shorts"],
                estimated_duration_sec=36.0,
            )

        # Default: moral_mini_story
        return ScriptDraft(
            title=topic.title,
            format_id=fmt_id,
            language=language,
            hook="Watch out! Grumpo's tall tower is wobbling!",
            hook_type="conflict_hook",
            scenes=[
                self._scene(
                    1, "grumpo", bible,
                    "Hold on! Why is my block tower leaning?",
                    "Tower leaning!", "surprised", "playroom",
                    "grabbing tall shaky wooden block stack", "zoom_in",
                ),
                self._scene(
                    2, "grumpo", bible,
                    "Mine! Keep away, every colourful block belongs to me!",
                    "Blocks are mine!", "naughty_grin", "playroom",
                    "hugging colourful wooden blocks close", "pan_left",
                ),
                self._scene(
                    3, "bobo", bible,
                    "Oopsie! One red cube landed square on my tummy!",
                    "Block bounced on tummy!", "happy", "playroom",
                    "giggling softly as foam cube bounces", "bounce",
                ),
                self._scene(
                    4, "pipo", bible,
                    "Ooh, let's find out why the narrow base tipped!",
                    "Why did it tip?", "talking", "playroom",
                    "kneeling beside wooden block base", "pan_right",
                ),
                self._scene(
                    5, "luna", bible,
                    "When friends share blocks, wide castles stand super steady!",
                    "Wide castles stay steady!", "talking", "playroom",
                    "placing wide blue foundation blocks", "zoom_in",
                ),
                self._scene(
                    6, "grumpo", bible,
                    "Whoa! Together our rainbow castle nearly touches ceiling clouds!",
                    "Rainbow castle rises!", "surprised", "playroom",
                    "stepping back amazed beside friends", "pan_left",
                ),
                self._scene(
                    7, "bobo", bible,
                    "Sharing turns makes every tall game twice as joyful!",
                    "Sharing feels great!", "happy", "playroom",
                    "giving friendly thumbs-up gesture", "bounce",
                ),
                self._scene(
                    8, "pipo", bible,
                    "Say it together! Share and build strong friends!",
                    "Share and build!", "happy", "playroom",
                    "cheering beside tall shared tower", "pan_right",
                ),
            ],
            lesson_or_fact=(
                "Sharing toys with friends lets everyone build stronger, happier games together."
            ),
            description=(
                f"{topic.theme}. Join Pipo, Grumpo, Luna, and Bobo for a gentle story about "
                "sharing! 100% original kids' Short from Pipo & Friends."
            ),
            hashtags=["#PipoAndFriends", "#SharingIsCaring", "#KidsMoralStory", "#Shorts"],
            estimated_duration_sec=36.0,
        )
