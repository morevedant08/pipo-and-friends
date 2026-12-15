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
        setting: str,
        action: str,
        motion: str,
    ) -> SceneLine:
        char = bible.get_character(char_id)
        visual_prompt = (
            f"{char.fixed_image_prompt}, {setting}, {action}, {bible.art_style.prompt_suffix}"
        )
        return SceneLine(
            scene_number=scene_number,
            speaker_id=char.id,
            speaker_name=char.name,
            line=line,
            on_screen_caption=caption,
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
                hook="Wait! Why do stars twinkle up high? Ooh, let's find out!",
                hook_type="curiosity_question",
                scenes=[
                    self._scene(
                        1,
                        "pipo",
                        bible,
                        "Look up, Luna! That tiny star keeps blinking at us tonight! "
                        "Is it winking hello?",
                        "Look! The star is blinking!",
                        "sunny twilight meadow under big starry sky",
                        "pointing upward excitedly with scarf fluttering",
                        "zoom_in",
                    ),
                    self._scene(
                        2,
                        "luna",
                        bible,
                        "Fun fact time! Stars always shine steady and bright. "
                        "Earth's breezy air wiggles their light!",
                        "Fun fact time! Air wiggles starlight!",
                        "glowing starry hilltop with swirling gentle wind ribbons",
                        "smiling calmly and pointing to star mark on ear",
                        "pan_left",
                    ),
                    self._scene(
                        3,
                        "bobo",
                        bible,
                        "Whoa! So moving air makes starlight dance? "
                        "Oopsie! I tried to wink back at it!",
                        "Moving air makes stars dance!",
                        "soft grass hill with laughing friends under stars",
                        "giggling clumsily while waving big gentle paws",
                        "bounce",
                    ),
                    self._scene(
                        4,
                        "luna",
                        bible,
                        "Yes, Bobo! Warm air and cool air bend the light as it travels down!",
                        "Breezy air bends the light!",
                        "pastel night sky showing gentle glowing starbeams",
                        "drawing glowing arc in the air happily",
                        "pan_right",
                    ),
                    self._scene(
                        5,
                        "pipo",
                        bible,
                        "Stars stay bright and steady all night. "
                        "Our breezy sky gives them a sparkly wiggle!",
                        "Sky air makes stars sparkle!",
                        "cozy starry meadow with friends smiling together",
                        "waving cheerfully at the camera",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Stars shine steady, and moving air around Earth makes them appear to twinkle."
                ),
                description=(
                    "Pipo and Bobo wonder why stars blink at night, and Luna explains the simple "
                    "science! Original kids' Short from Pipo & Friends."
                ),
                hashtags=["#PipoAndFriends", "#KidsScience", "#FunFactsForKids", "#Shorts"],
                estimated_duration_sec=43.0,
            )

        if fmt_id == "quiz_time":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Hoo-hoo! Can you guess which cozy animal sleeps upside down?",
                hook_type="riddle_quiz",
                scenes=[
                    self._scene(
                        1,
                        "professor_hoot",
                        bible,
                        "Quiz time, little explorers! "
                        "Is it a sleepy bat, a green frog, or a bouncy duck?",
                        "Bat, frog, or duck?",
                        "sunny treehouse classroom with colorful chalkboard",
                        "adjusting round glasses and pointing feather",
                        "zoom_in",
                    ),
                    self._scene(
                        2,
                        "pipo",
                        bible,
                        "Ooh, let's find out! Think fast now! "
                        "Three, two, one! Ready to shout your guess?",
                        "Three, two, one! Guess!",
                        "bright meadow clearing with question bubbles",
                        "tapping chin curiously with big bright eyes",
                        "bounce",
                    ),
                    self._scene(
                        3,
                        "bobo",
                        bible,
                        "Oopsie! Frogs hop on lily pads and ducks float. "
                        "Could it be the little bat?",
                        "Could it be the bat?",
                        "sunny pond edge with cheerful lily pads",
                        "thinking gently with finger on round chin",
                        "pan_left",
                    ),
                    self._scene(
                        4,
                        "luna",
                        bible,
                        "Fun fact time! Yes, it is the sleepy bat! "
                        "Tiny bats hang upside down safely!",
                        "It is the sleepy bat!",
                        "cozy starry branch silhouette with cute smiling bat",
                        "raising paws happily to reveal answer",
                        "pan_right",
                    ),
                    self._scene(
                        5,
                        "professor_hoot",
                        bible,
                        "Hoo-hoo! Great guessing, friends! "
                        "Keep asking bright questions every single sunny day!",
                        "Hoo-hoo! Great job, friends!",
                        "cheerful treehouse porch with confetti stars",
                        "cheering warmly with wings spread",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact="Bats hang upside down to rest safely high up and take off quickly.",
                description=(
                    "Play a quick animal quiz with Professor Hoot, Pipo, and Luna! "
                    "Educational Shorts for ages 4-7."
                ),
                hashtags=["#PipoAndFriends", "#KidsQuiz", "#AnimalFacts", "#Shorts"],
                estimated_duration_sec=43.0,
            )

        if fmt_id == "funny_moment":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Uh-oh! Who ate all the blueberry cookies? Look at those crumbs!",
                hook_type="mystery_giggle",
                scenes=[
                    self._scene(
                        1,
                        "bobo",
                        bible,
                        "Oopsie! The cookie jar is totally empty! "
                        "Who took all our yummy blueberry treats?",
                        "Cookie jar is empty!",
                        "sunny picnic blanket with an empty glass cookie jar",
                        "scratching head gently with surprised wide eyes",
                        "zoom_in",
                    ),
                    self._scene(
                        2,
                        "trixy",
                        bible,
                        "Wasn't me! Maybe a sleepy wind goblin flew in "
                        "and ate every single cookie!",
                        "Wasn't me! A goblin?",
                        "picnic lawn with bright blue crumbs on Trixy's nose",
                        "giggling nervously while hiding striped tail behind back",
                        "pan_left",
                    ),
                    self._scene(
                        3,
                        "pipo",
                        bible,
                        "Wait, Trixy! Look closely at your nose! "
                        "Bright blue crumbs lead right to you!",
                        "Blue crumbs on your nose!",
                        "close-up sunny grass showing blue crumb trail",
                        "pointing kindly with a funny surprised smile",
                        "bounce",
                    ),
                    self._scene(
                        4,
                        "trixy",
                        bible,
                        "Okay, it was me! I got too hungry. I am truly sorry, sweet Bobo!",
                        "Okay, it was me! Sorry!",
                        "sunny picnic mat with apologetic smile",
                        "holding paws politely in honest apology",
                        "pan_right",
                    ),
                    self._scene(
                        5,
                        "bobo",
                        bible,
                        "Thanks for telling the truth, Trixy! "
                        "Let's help bake a fresh warm batch together!",
                        "Let's bake together!",
                        "warm cozy kitchen table with mixing bowl and happy friends",
                        "offering big friendly hug and warm smile",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Telling the truth right away builds trust and fixes mistakes with friends."
                ),
                description=(
                    "Trixy tells a silly fib about missing cookies until blue crumbs give her away!"
                    " A gentle lesson in honesty from Pipo & Friends."
                ),
                hashtags=["#PipoAndFriends", "#HonestyForKids", "#KidsStories", "#Shorts"],
                estimated_duration_sec=43.0,
            )

        if fmt_id == "good_habits":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Muddy paws before snack time? Wait! Let's wash up super fast!",
                hook_type="action_challenge",
                scenes=[
                    self._scene(
                        1,
                        "bobo",
                        bible,
                        "Oopsie! My paws got super muddy digging flowers! "
                        "Can I grab a crunchy red apple?",
                        "Muddy paws before snack!",
                        "sunny garden porch next to shiny apple basket",
                        "holding up cute mud-speckled paws",
                        "zoom_in",
                    ),
                    self._scene(
                        2,
                        "pipo",
                        bible,
                        "Ooh, let's find out how soap bubbles help! "
                        "Scrub palms, fingers, and thumbs nice and slow!",
                        "Scrub bubbles front and back!",
                        "bright pastel sink area with giant floating soap bubbles",
                        "showing bubbly paws happily",
                        "pan_right",
                    ),
                    self._scene(
                        3,
                        "grumpo",
                        bible,
                        "Mine! I want the biggest foam crown! "
                        "Hey, washing paws is actually pretty fun!",
                        "Biggest bubble is fun!",
                        "playful wash station filled with rainbow bubbles",
                        "making funny big foam crown while smiling slightly",
                        "bounce",
                    ),
                    self._scene(
                        4,
                        "luna",
                        bible,
                        "Fun fact time! Twenty seconds of bubbly soap "
                        "washes tiny hidden germs right away!",
                        "Twenty seconds washes germs!",
                        "sparkling sink counter with clock showing twenty seconds",
                        "pointing at cheerful bubble timer",
                        "pan_left",
                    ),
                    self._scene(
                        5,
                        "pipo",
                        bible,
                        "Rinse with clean water and pat dry! "
                        "Now sparkling clean paws can enjoy snacks!",
                        "Clean paws, happy snacks!",
                        "cheerful sunny picnic table with sparkling clean paws",
                        "sharing shiny apples with friends",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Washing hands with soap for twenty seconds washes away germs before eating."
                ),
                description=(
                    "Bobo, Pipo, and Grumpo turn handwashing before snacks into bubbly fun! "
                    "Healthy habits for kids."
                ),
                hashtags=["#PipoAndFriends", "#GoodHabits", "#KidsLearning", "#Shorts"],
                estimated_duration_sec=43.0,
            )

        if fmt_id == "rhyme_song":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Ooh, let's find out! Clap your paws and sing a bright kindness rhyme!",
                hook_type="singalong_hook",
                scenes=[
                    self._scene(
                        1,
                        "pipo",
                        bible,
                        "One kind smile wakes up the sun. "
                        "Sharing one toy makes playtime twice as fun!",
                        "One smile wakes the sun!",
                        "sunny yellow meadow with musical notes floating",
                        "clapping paws rhythmically with scarf bouncing",
                        "bounce",
                    ),
                    self._scene(
                        2,
                        "luna",
                        bible,
                        "Two gentle words like please and thank you. "
                        "Brighten up a friend the whole day through!",
                        "Please and thank you!",
                        "lavender flower garden with floating pastel music notes",
                        "dancing gently with star-marked ear swaying",
                        "pan_left",
                    ),
                    self._scene(
                        3,
                        "bobo",
                        bible,
                        "Oopsie! When blocks fall down on the floor. "
                        "Three helping paws stack up even more!",
                        "Helping paws stack more!",
                        "cozy sunny playroom rug with colorful wooden blocks",
                        "scooping blocks cheerfully with big gentle arms",
                        "zoom_in",
                    ),
                    self._scene(
                        4,
                        "grumpo",
                        bible,
                        "Mine turns into ours when we play along. "
                        "Even grumpy little monsters love this happy song!",
                        "Mine turns into ours!",
                        "playroom corner with rainbow banner and smiling friends",
                        "tapping foot happily despite silly frown",
                        "pan_right",
                    ),
                    self._scene(
                        5,
                        "pipo",
                        bible,
                        "Clap, smile, share, and wave hooray! "
                        "Kindness helps Pipo and Friends win every single day!",
                        "Kindness wins every day!",
                        "bright meadow celebration with confetti stars",
                        "waving cheerfully with friends",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Simple polite words and sharing turns make playtime joyful for everyone."
                ),
                description=(
                    "Sing along with Pipo, Luna, Bobo, and Grumpo in this cheerful kindness rhyme! "
                    "Original kids' Short."
                ),
                hashtags=["#PipoAndFriends", "#KidsRhyme", "#KindnessSong", "#Shorts"],
                estimated_duration_sec=44.0,
            )

        if fmt_id == "festival_seasonal":
            return ScriptDraft(
                title=topic.title,
                format_id=fmt_id,
                language=language,
                hook="Look at all these warm paper lanterns! Why is everyone smiling today?",
                hook_type="festive_wonder",
                scenes=[
                    self._scene(
                        1,
                        "luna",
                        bible,
                        "Fun fact time! During joyful light festivals, "
                        "families share bright lanterns and sweet treats!",
                        "Lanterns and sweet treats!",
                        "twilight courtyard glowing with warm colorful paper lanterns",
                        "holding glowing yellow paper lantern gently",
                        "zoom_in",
                    ),
                    self._scene(
                        2,
                        "bobo",
                        bible,
                        "Oopsie! My lantern ribbon got tangled up! "
                        "Could someone help me tie a neat bow?",
                        "Oopsie! Tangled ribbon!",
                        "festive porch with colorful ribbons and paper stars",
                        "holding colorful ribbon bundle clumsily",
                        "bounce",
                    ),
                    self._scene(
                        3,
                        "pipo",
                        bible,
                        "Ooh, let's find out! Hold this warm corner "
                        "while I tie the green ribbon tight!",
                        "Let's tie it together!",
                        "lantern crafting table with paper stars and glue",
                        "tying neat bow happily with green scarf waving",
                        "pan_left",
                    ),
                    self._scene(
                        4,
                        "grumpo",
                        bible,
                        "Mine! Wait, your lantern shines brighter beside mine! "
                        "Let's hang all our lanterns together!",
                        "Brighter together!",
                        "glowing courtyard stringing rainbow lanterns side by side",
                        "hanging teal lantern right beside Pipo's yellow lantern",
                        "pan_right",
                    ),
                    self._scene(
                        5,
                        "pipo",
                        bible,
                        "Happy cozy festival, friends! Sharing warm light "
                        "and kindness makes every season sparkle bright!",
                        "Share warm light and kindness!",
                        "starry festive garden lit with warm glowing lanterns",
                        "cheering together under twinkling paper lanterns",
                        "zoom_in",
                    ),
                ],
                lesson_or_fact=(
                    "Festivals celebrate kindness, teamwork, and sharing joyful light with friends."
                ),
                description=(
                    f"{topic.theme}. Celebrate together with Pipo & Friends in a warm "
                    "seasonal Short!"
                ),
                hashtags=["#PipoAndFriends", "#KidsFestival", "#KindnessCounts", "#Shorts"],
                estimated_duration_sec=43.0,
            )

        # Default: moral_mini_story
        return ScriptDraft(
            title=topic.title,
            format_id=fmt_id,
            language=language,
            hook="Look at Grumpo guarding every block! Will anyone help build the tower?",
            hook_type="conflict_hook",
            scenes=[
                self._scene(
                    1,
                    "grumpo",
                    bible,
                    "Mine! All red, yellow, and blue blocks are mine! I can build high alone!",
                    "Mine! All blocks are mine!",
                    "bright sunny playroom floor with colorful wooden blocks",
                    "hugging pile of wooden blocks with funny grumpy frown",
                    "zoom_in",
                ),
                self._scene(
                    2,
                    "bobo",
                    bible,
                    "Oopsie! Your tall tower just wobbled sideways! "
                    "Let's help catch all the falling blocks!",
                    "Oopsie! Tower wobbled!",
                    "playroom rug with wooden blocks wobbling gently",
                    "reaching out kindly with big soft paws",
                    "bounce",
                ),
                self._scene(
                    3,
                    "pipo",
                    bible,
                    "Ooh, let's find out! When friends share blocks, "
                    "we build towers twice as strong!",
                    "Sharing builds twice as strong!",
                    "cheerful sunlit playroom with friends stacking blocks together",
                    "placing bright block carefully on shared tower",
                    "pan_left",
                ),
                self._scene(
                    4,
                    "luna",
                    bible,
                    "Look how steady our wide base looks now! "
                    "Teamwork makes every colourful bridge stay safe!",
                    "Teamwork makes towers steady!",
                    "sunlit playroom showing colorful wide block castle base",
                    "smiling warmly while stacking lavender and gold blocks",
                    "pan_right",
                ),
                self._scene(
                    5,
                    "grumpo",
                    bible,
                    "Whoa! Our shared castle touched the puffy clouds! "
                    "Sharing really is way more fun!",
                    "Sharing is way more fun!",
                    "playroom filled with tall rainbow block castle and smiling friends",
                    "smiling proudly next to giant shared castle",
                    "zoom_in",
                ),
            ],
            lesson_or_fact=(
                "Sharing toys with friends lets everyone build bigger, happier games together."
            ),
            description=(
                f"{topic.theme}. Join Pipo, Grumpo, Luna, and Bobo for a gentle story about "
                "sharing! 100% original kids' Short from Pipo & Friends."
            ),
            hashtags=["#PipoAndFriends", "#SharingIsCaring", "#KidsMoralStory", "#Shorts"],
            estimated_duration_sec=43.0,
        )
