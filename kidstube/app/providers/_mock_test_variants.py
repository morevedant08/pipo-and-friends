"""TEST DATA ONLY: Small deterministic mock script variants for pipeline & eval-scripts testing.

These fixtures exist solely so local mock runs, batch retries, and `kidstube eval-scripts`
can exercise the validation, safety, and variety pipelines without a real LLM.
Mock results verify pipeline plumbing—never real LLM quality.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas.config import CharacterBible
from app.schemas.pipeline import SceneLine, ScriptDraft


@dataclass(frozen=True)
class MockSceneSpec:
    speaker_id: str
    line: str
    caption: str
    setting: str
    action: str
    motion: str


@dataclass(frozen=True)
class MockScriptSpec:
    title: str
    hook: str
    hook_type: str
    scenes: tuple[MockSceneSpec, ...]
    lesson_or_fact: str
    description: str
    hashtags: tuple[str, ...]


# TEST DATA ONLY: 2 compact alternative variants per format (variant 0 stays in MockLLMProvider).
TEST_MOCK_VARIANTS: dict[str, tuple[MockScriptSpec, ...]] = {
    "moral_mini_story": (
        MockScriptSpec(
            title="Trixy and the Missing Paint Brushes",
            hook="Who hid every colourful paintbrush? Look at those purple paw prints!",
            hook_type="mystery_giggle",
            scenes=(
                MockSceneSpec(
                    "trixy",
                    "Wasn't me! Maybe a floating breeze carried the brushes behind the oak tree!",
                    "Wasn't me! Maybe wind!",
                    "sunny art meadow with easel and empty cup",
                    "hiding purple paw behind striped tail playfully",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Look at those bright purple prints right beside your shoes!",
                    "Purple prints by your shoes!",
                    "pastel art path dotted with tiny purple paw prints",
                    "pointing gently down with wide surprised smile",
                    "bounce",
                ),
                MockSceneSpec(
                    "trixy",
                    "Okay, it was me! I wanted to paint a secret rainbow first. Sorry!",
                    "Okay, it was me! Sorry!",
                    "sunlit easel corner with bright paint pots",
                    "returning brushes gently with honest smile",
                    "pan_left",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out! Watch how big our shared rainbow mural looks right now!",
                    "Shared rainbow mural!",
                    "bright meadow canvas with four friends painting",
                    "sweeping cheerful yellow arch across shared paper",
                    "pan_right",
                ),
                MockSceneSpec(
                    "luna",
                    "Friends tell the truth quickly. "
                    "When we paint side by side, everyone shares joy!",
                    "Truth and sharing bring joy!",
                    "finished rainbow banner hanging between two trees",
                    "smiling warmly beside colourful painting",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Being honest quickly and sharing art supplies makes playtime brighter.",
            description="Trixy learns honesty and teamwork while painting a meadow mural.",
            hashtags=("#PipoAndFriends", "#HonestyCounts", "#Shorts"),
        ),
        MockScriptSpec(
            title="Grumpo and the Sunny Slide Turn",
            hook="Why is Grumpo sitting on the slide? Nobody else can go down!",
            hook_type="conflict_hook",
            scenes=(
                MockSceneSpec(
                    "grumpo",
                    "Mine! This shiny yellow park slide belongs only to me all morning!",
                    "Mine! Slide is mine!",
                    "sunny playground slide with blue sky",
                    "crossing arms with comical grumpy frown",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "pipo",
                    "Taking turns is super quick! You zoom down, then cheer for your friend!",
                    "Zoom down and cheer!",
                    "cheerful playground lawn with friends waiting kindly",
                    "waving green scarf cheerfully near ladder",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Watch me wiggle down slowly! Who wants a big sunny high-five?",
                    "Oopsie! Sunny high-five!",
                    "bright yellow slide landing on soft green grass",
                    "sliding gently with big happy giggle",
                    "bounce",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Wait! Cheering at the bottom feels way better than sitting still alone!",
                    "Cheering feels great!",
                    "playground bottom with friends laughing together",
                    "clapping paws with surprised happy grin",
                    "pan_right",
                ),
                MockSceneSpec(
                    "luna",
                    "Taking turns keeps the slide moving fast. "
                    "Now every happy friend gets to soar down!",
                    "Take turns, soar together!",
                    "pastel playground celebration under sunny clouds",
                    "cheering beside friends on swings and slide",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Taking turns lets every friend join the game and laugh together.",
            description="Grumpo discovers taking turns on the slide is way more fun.",
            hashtags=("#PipoAndFriends", "#TakeTurns", "#Shorts"),
        ),
    ),
    "fun_fact": (
        MockScriptSpec(
            title="How Do Butterflies Taste Sweet Flowers?",
            hook="Wait! Can a butterfly taste sweet nectar using its tiny feet?",
            hook_type="curiosity_question",
            scenes=(
                MockSceneSpec(
                    "pipo",
                    "Look, Luna! That orange butterfly landed on a daisy and stood still!",
                    "Butterfly on a daisy!",
                    "sunny wildflower garden with bright daisies",
                    "kneeling gently beside bright daisy bloom",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Butterflies have tiny taste sensors right on their feet!",
                    "Fun fact! Taste with feet!",
                    "pastel garden closeup with friendly butterfly",
                    "pointing calmly toward cute butterfly perched on petal",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Imagine tasting warm berry muffins just by stepping on your plate!",
                    "Tasting with feet? Silly!",
                    "sunny picnic mat with imaginary muffin thought cloud",
                    "giggling gently while lifting one round foot",
                    "bounce",
                ),
                MockSceneSpec(
                    "luna",
                    "Those foot sensors tell the butterfly if a flower holds sweet tasty nectar!",
                    "Feet check sweet nectar!",
                    "glowing sunlit flower meadow with fluttering petals",
                    "smiling gently as butterfly sips flower nectar",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Nature gives tiny wings such clever tools! "
                    "Thank you for sharing sweet sunny flower nectar!",
                    "Clever nature tools!",
                    "warm wildflower hill with smiling cast",
                    "waving goodbye to fluttering garden butterfly",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Butterflies have tiny sensors on their feet to tell if flowers hold food."
            ),
            description="Luna explains how butterflies use sensors on their feet to check flowers.",
            hashtags=("#PipoAndFriends", "#NatureFacts", "#Shorts"),
        ),
        MockScriptSpec(
            title="Why Do Rainbows Show Bright Stripes?",
            hook="Look up after the rain! Where did that giant rainbow curve come from?",
            hook_type="festive_wonder",
            scenes=(
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Did somebody spill seven giant jars of paint across the sky?",
                    "Seven paint jars spilled?",
                    "fresh green hill after spring rain shower",
                    "pointing upward with amazed round eyes",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Sunlight holds hidden colours inside every bright warm beam!",
                    "Light holds hidden colours!",
                    "pastel sky with sunbeam and floating raindrop",
                    "drawing gentle colour arc across sky",
                    "pan_left",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out! Tiny raindrops bend sunlight like little glass prisms!",
                    "Raindrops bend sunlight!",
                    "sparkling misty meadow with glowing rainbow arc",
                    "holding small clear prism beside sunny cloud",
                    "bounce",
                ),
                MockSceneSpec(
                    "luna",
                    "Red, orange, yellow, green, blue, and violet fan out cleanly together!",
                    "Six bright colours fan out!",
                    "bright pastel rainbow stretching over meadow",
                    "naming each glowing stripe cheerfully",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Sunbeams and raindrops team up to paint a bright sky bridge! "
                    "Look how tall it shines!",
                    "Sun and rain paint rainbows!",
                    "sunny wet grass with cheering friends",
                    "waving under cheerful rainbow arch",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Raindrops bend white sunlight so its hidden rainbow colours shine out.",
            description="Luna and Pipo show how sunbeams and raindrops create colourful rainbows.",
            hashtags=("#PipoAndFriends", "#RainbowScience", "#Shorts"),
        ),
    ),
    "quiz_time": (
        MockScriptSpec(
            title="Professor Hoot's Clever Ocean Quiz",
            hook="Hoo-hoo! Can you guess which ocean friend carries a spiral shell house?",
            hook_type="riddle_quiz",
            scenes=(
                MockSceneSpec(
                    "professor_hoot",
                    "Listen close, explorers! Is it a sea snail, a clownfish, or a jellyfish?",
                    "Snail, fish, or jelly?",
                    "sunny sandy beach classroom with shell easel",
                    "pointing feather at three ocean cards",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out! Count with me now! Three, two, one, shout!",
                    "Three, two, one, shout!",
                    "pastel shoreline with colourful wave bubbles",
                    "cupping paws around mouth excitedly",
                    "bounce",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Jellyfish wiggle like soft umbrellas, and little fish swim fast!",
                    "Jellyfish wiggle like umbrellas!",
                    "shallow bright tidepool with clear ripples",
                    "waving paws gently like swimming jellyfish",
                    "pan_left",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Yes, the sea snail grows a sturdy swirl shell home!",
                    "Sea snail carries its shell!",
                    "pastel tidepool rock with cute smiling spiral snail",
                    "pointing to neat spiral shell gently",
                    "pan_right",
                ),
                MockSceneSpec(
                    "professor_hoot",
                    "Smart guessing, explorers! "
                    "Stay curious about every cozy little creature swimming inside the sea!",
                    "Great job, explorers!",
                    "sunny beach porch with cheering cast",
                    "tipping blue glasses with proud warm smile",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Sea snails grow a sturdy spiral shell that keeps them safe inside.",
            description="Guess which sea creature carries a spiral shell home in this kids' quiz!",
            hashtags=("#PipoAndFriends", "#OceanQuiz", "#Shorts"),
        ),
        MockScriptSpec(
            title="Professor Hoot's Backyard Bug Quiz",
            hook="Which tiny spotted garden bug helps plants by munching pesky garden aphids?",
            hook_type="curiosity_question",
            scenes=(
                MockSceneSpec(
                    "professor_hoot",
                    "Hoo-hoo! Can you guess? Is it a red ladybug, a snail, or a worm?",
                    "Ladybug, snail, or worm?",
                    "sunny garden desk with leaf magnifying glass",
                    "adjusting round glasses warmly",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ready to pick? Think of bright red wings with cute black polka dots!",
                    "Red wings, black dots!",
                    "bright green leaf garden with sunbeams",
                    "holding magnifying glass near leafy bush",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Three, two, one! Did you shout out the shiny red ladybug?",
                    "Three, two, one! Ladybug!",
                    "flowerbed edge with cheerful smiling bug",
                    "bouncing happily with gentle wave",
                    "bounce",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Yes! Ladybugs protect garden leaves by eating tiny leaf pests!",
                    "Ladybugs protect garden leaves!",
                    "vibrant rosebush covered in healthy green leaves",
                    "smiling at helpful ladybug on leaf",
                    "pan_right",
                ),
                MockSceneSpec(
                    "professor_hoot",
                    "Bravo, little nature helpers! Tiny garden bugs do big helpful work!",
                    "Tiny bugs do big work!",
                    "sunny garden bench with cheering friends",
                    "spreading wings cheerfully under blossoms",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Ladybugs help gardens stay healthy by eating tiny plant-eating bugs.",
            description="Join Professor Hoot's garden bug quiz and meet helpful ladybugs!",
            hashtags=("#PipoAndFriends", "#BugQuiz", "#Shorts"),
        ),
    ),
    "rhyme_song": (
        MockScriptSpec(
            title="Bounce and Count Five Garden Colours",
            hook="Tap your toes and count bright garden colours in one bouncy beat!",
            hook_type="singalong_hook",
            scenes=(
                MockSceneSpec(
                    "pipo",
                    "One bright sunbeam yellow and round. Wakes tiny daisies up from the ground!",
                    "One yellow sunbeam!",
                    "sunny yellow daisy hill with musical notes",
                    "bouncing rhythmically with bright grin",
                    "bounce",
                ),
                MockSceneSpec(
                    "luna",
                    "Two soft petals lavender blue. Swaying gently in morning dew!",
                    "Two lavender petals!",
                    "pastel lavender meadow with floating notes",
                    "swaying gently with tall floppy ears",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Three green frogs jump high! Splash and giggle beneath the sky!",
                    "Three green frogs jump!",
                    "bright garden pond with three cute frogs",
                    "hopping cheerfully beside lily pad",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Four orange pumpkins sitting in rows. Even grumpy pals wiggle their toes!",
                    "Four orange pumpkins!",
                    "cozy garden patch with four bright pumpkins",
                    "tapping foot cheerfully to beat",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Five red berries shiny and sweet. "
                    "Sing one two three four five to the happy beat!",
                    "Count one to five!",
                    "sunny berry bush with dancing friends",
                    "clapping paws with cheering cast",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Counting colours in nature turns singing and learning into joyful play."
            ),
            description="Sing and count from one to five across bright garden colours!",
            hashtags=("#PipoAndFriends", "#CountingSong", "#Shorts"),
        ),
        MockScriptSpec(
            title="Stretch Like a Tall Tree Rhyme",
            hook="Reach up high and wiggle your paws! Time for a morning stretch rhyme!",
            hook_type="action_challenge",
            scenes=(
                MockSceneSpec(
                    "pipo",
                    "Stretch up tall like a leafy oak tree. Wave your branches wild and free!",
                    "Stretch like an oak tree!",
                    "sunny morning clearing with gentle breeze",
                    "reaching both paws upward toward pastel sky",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "luna",
                    "Hop like a bunny light and neat. Softly land on bouncy feet!",
                    "Hop light and neat!",
                    "soft green lawn with floating daisies",
                    "giving tidy playful bunny hop",
                    "bounce",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Roll shoulders round and slow. Breathe in deep and let worries go!",
                    "Breathe in, let go!",
                    "warm pastel hillside with glowing sun",
                    "rolling shoulders calmly with peaceful smile",
                    "pan_left",
                ),
                MockSceneSpec(
                    "trixy",
                    "Spin in a circle tiny and quick. Tap your tail like a magic trick!",
                    "Spin tiny and quick!",
                    "flower garden circle with swirling ribbons",
                    "twirling joyfully with striped tail",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Stand up straight and smile hooray! Now we feel ready for a bright new day!",
                    "Ready for a bright day!",
                    "bright sunny hill with cheering friends",
                    "waving happily after stretching together",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Morning stretching and deep breaths wake up bodies and calm busy minds."
            ),
            description="Stretch, hop, and breathe with Pipo and friends in this movement rhyme.",
            hashtags=("#PipoAndFriends", "#KidsMovement", "#Shorts"),
        ),
    ),
    "good_habits": (
        MockScriptSpec(
            title="Tidy Up the Toy Box Race",
            hook="Toys everywhere across the floor! Can we tidy up before the bell?",
            hook_type="action_challenge",
            scenes=(
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Blocks, balls, and crayons rolled across our whole playroom rug!",
                    "Toys all over the rug!",
                    "colorful playroom scattered with blocks and balls",
                    "stepping carefully over plush ball",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Mine! Picking up alone takes forever! Why should I move all these blocks?",
                    "Picking up takes forever!",
                    "playroom corner beside wooden toy chest",
                    "sitting beside toy box with dramatic frown",
                    "pan_left",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out! You grab blue blocks while I scoop yellow balls!",
                    "Grab blue, scoop yellow!",
                    "sunny playroom with friends sorting toys by colour",
                    "tossing bright yellow ball neatly into basket",
                    "bounce",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Sorting one spot each finishes big chores in seconds!",
                    "Sorting finishes fast!",
                    "neat tidy shelf with labelled toy bins",
                    "sliding crayon cup gently onto shelf",
                    "pan_right",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Whoa! Our soft rug is spotless already! "
                    "Clean floors give us lots of room to dance!",
                    "Spotless rug, room to dance!",
                    "bright clean playroom with happy cheering cast",
                    "doing happy little victory hop by toy box",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Tidying toys together makes cleanup fast and keeps playrooms safe.",
            description="Watch Pipo, Bobo, Luna, and Grumpo turn toy cleanup into teamwork!",
            hashtags=("#PipoAndFriends", "#TidyUp", "#Shorts"),
        ),
        MockScriptSpec(
            title="Sparkly Brush-Your-Teeth Two-Minute Song",
            hook="Time for cozy pajamas! Wait, did we brush every sleepy tooth yet?",
            hook_type="singalong_hook",
            scenes=(
                MockSceneSpec(
                    "pipo",
                    "Grab your soft green toothbrush. Add one tiny pea drop of fresh minty paste!",
                    "Tiny pea of minty paste!",
                    "pastel bathroom sink with colourful cups",
                    "holding tiny green toothbrush cheerfully",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "luna",
                    "Brush gentle circles round and round! "
                    "Clean front, back, and cute cheeky molars too!",
                    "Gentle circles round and round!",
                    "bright mirror counter with sparkly bubbles",
                    "brushing in cute circular motions",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Don't forget a gentle brush across your sleepy pink tongue too!",
                    "Gentle brush on tongue!",
                    "warm cozy sink step-stool with smiling hippo",
                    "grinning wide with foamy toothpaste moustache",
                    "bounce",
                ),
                MockSceneSpec(
                    "trixy",
                    "Spit out the foam and rinse your brush super clean under cool running water!",
                    "Rinse brush nice and clean!",
                    "sparkling clean sink with neat toothbrush stand",
                    "setting striped brush neatly in cup",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Sparkly bright smiles ready for bedtime stories! Sweet dreams, everybody!",
                    "Sparkly bedtime smiles!",
                    "cozy starry bedroom doorway with smiling cast",
                    "flashing shiny clean toothy grin",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Brushing teeth gently in circles every morning and night keeps smiles strong."
            ),
            description="Join Pipo and friends for a joyful bedtime tooth-brushing routine!",
            hashtags=("#PipoAndFriends", "#BrushYourTeeth", "#Shorts"),
        ),
    ),
    "funny_moment": (
        MockScriptSpec(
            title="Bobo's Giant Bubblegum Hat Mix-Up",
            hook="Why is Bobo wearing a giant wobbly mixing bowl on his head?",
            hook_type="mystery_giggle",
            scenes=(
                MockSceneSpec(
                    "bobo",
                    "Oopsie! I tossed my polka-dot sunhat high and caught this shiny metal bowl!",
                    "Caught a metal bowl!",
                    "sunny picnic yard with picnic basket and bowl",
                    "balancing shiny mixing bowl atop round ears",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "trixy",
                    "Haha! Wait, look! That silver bowl makes you look like a pancake chef!",
                    "Bobo the pancake chef!",
                    "picnic lawn with giggling friends",
                    "pointing playfully while giggling with striped tail",
                    "bounce",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Mine! Hey, where did my berry snack bowl go? Check your head, Bobo!",
                    "Hey, that is my bowl!",
                    "wooden picnic bench with missing berry bowl",
                    "squinting playfully at Bobo's shiny hat",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oh! Here is your bowl, Grumpo! And look, my sunhat landed on your bush!",
                    "Found hat on the bush!",
                    "flowering bush wearing Bobo's polka-dot hat",
                    "swapping bowl and sunhat with goofy blush",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Laughing at silly mix-ups together turns tiny oopsies into sunny memories!",
                    "Silly mix-ups bring giggles!",
                    "picnic blanket with friends eating sweet berries",
                    "toasting berry cups with laughing friends",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Laughing kindly at silly mix-ups makes playtime warm and relaxed.",
            description="Bobo accidentally puts on Grumpo's mixing bowl instead of his sunhat!",
            hashtags=("#PipoAndFriends", "#FunnyShorts", "#Shorts"),
        ),
        MockScriptSpec(
            title="Trixy's Sneezy Flour Cloud Surprise",
            hook="Who turned Trixy from bright orange into a fluffy snow-white raccoon?",
            hook_type="conflict_hook",
            scenes=(
                MockSceneSpec(
                    "trixy",
                    "Wasn't me! Okay, it was me! I peeked inside the flour sack and sneezed!",
                    "Okay, it was me! Achoo!",
                    "cozy sunny bakery table with soft white flour poof",
                    "shaking cute white-dusted ears playfully",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! You look like a frosted winter donut hopping across the kitchen!",
                    "A frosted winter donut!",
                    "sunny pastel kitchen with mixing spoons",
                    "chuckling warmly while holding soft towel",
                    "bounce",
                ),
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out how fast one gentle broom sweeps up flour snow!",
                    "Sweep up the flour snow!",
                    "tidy kitchen floor with mini dustpan and brush",
                    "sweeping white flour cloud neatly together",
                    "pan_left",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Soft wheat flour makes our yummy warm bread rise high!",
                    "Flour bakes warm bread!",
                    "warm oven counter with golden mini loaves",
                    "wiping table sparkling clean with towel",
                    "pan_right",
                ),
                MockSceneSpec(
                    "trixy",
                    "Sorry for the giant sneeze! Now let's share warm toasted honey bread!",
                    "Share warm honey bread!",
                    "cheerful bakery table with friends smiling cleanly",
                    "passing basket of golden mini rolls",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Owning up to a funny kitchen mess and helping clean keeps everyone smiling."
            ),
            description="Trixy sneezes in the flour bowl and helps clean up before snack time!",
            hashtags=("#PipoAndFriends", "#KitchenGiggles", "#Shorts"),
        ),
    ),
    "festival_seasonal": (
        MockScriptSpec(
            title="Planting Tiny Spring Sprouts Together",
            hook="Look at these tiny brown seeds! What colourful surprise sleeps inside them?",
            hook_type="festive_wonder",
            scenes=(
                MockSceneSpec(
                    "pipo",
                    "Ooh, let's find out! Today is Earth Care Day across our sunny town!",
                    "Happy Earth Care Day!",
                    "sunny garden bed with tiny seed packets",
                    "digging gentle finger hole in warm soil",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "luna",
                    "Fun fact time! Every tiny seed holds a baby plant waiting for sun and rain!",
                    "Seeds hold baby plants!",
                    "pastel soil bed with sunbeam and watering can",
                    "tucking tiny sunflower seed gently under dirt",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Careful with the watering can so we give a gentle sprinkle!",
                    "Gentle water sprinkle!",
                    "flower box sprinkled with soft misty drops",
                    "pouring gentle drizzle from blue watering can",
                    "bounce",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Mine! Wait, our whole row of sprouts looks greener "
                    "when we water side by side!",
                    "Greener side by side!",
                    "long garden planter sprouting bright green leaves",
                    "patting warm soil kindly around sprout",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Caring for soil, water, and tiny trees keeps our whole green Earth happy!",
                    "Care for our green Earth!",
                    "blooming sunny garden with smiling cast",
                    "waving beside sprouting sunflowers",
                    "zoom_in",
                ),
            ),
            lesson_or_fact="Planting seeds and watering gently helps care for our shared Earth.",
            description=(
                "Celebrate Earth Care Day by planting sunflower seeds with Pipo and friends!"
            ),
            hashtags=("#PipoAndFriends", "#EarthDayKids", "#Shorts"),
        ),
        MockScriptSpec(
            title="Cozy Winter Paper Star Scarves",
            hook="Chilly snowy breeze outside! Why are friends cutting sparkly paper stars?",
            hook_type="curiosity_question",
            scenes=(
                MockSceneSpec(
                    "luna",
                    "During cozy winter sharing week, friends craft paper stars and warm gifts!",
                    "Cozy winter craft week!",
                    "warm indoor rug beside frosted pastel window",
                    "folding bright gold paper star carefully",
                    "zoom_in",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Mine! Brrr, my spikes feel chilly! Hey, I have two warm scarves!",
                    "I have two warm scarves!",
                    "snowy porch bench with soft woven scarves",
                    "hugging fuzzy orange and teal scarves",
                    "pan_left",
                ),
                MockSceneSpec(
                    "bobo",
                    "Oopsie! Look at little shivering Bobo without a cozy scarf today!",
                    "Forgot my cozy scarf!",
                    "gentle snowy garden with falling soft flakes",
                    "wrapping arms warmly with cute shiver",
                    "bounce",
                ),
                MockSceneSpec(
                    "grumpo",
                    "Here, Bobo! Sharing my extra fuzzy scarf keeps both of us nice and toasty!",
                    "Share a fuzzy scarf!",
                    "cozy snowy porch with friends sharing warm wool",
                    "draping warm orange scarf gently over Bobo",
                    "pan_right",
                ),
                MockSceneSpec(
                    "pipo",
                    "Warm fuzzy scarves, bright gold paper stars, "
                    "and kind hearts melt away winter chills!",
                    "Kind hearts keep us warm!",
                    "twinkling winter window hung with gold paper stars",
                    "cheering beside friends in cozy scarves",
                    "zoom_in",
                ),
            ),
            lesson_or_fact=(
                "Sharing warm clothes and handmade crafts makes winter cozy for neighbours."
            ),
            description="Grumpo shares an extra scarf during winter crafting week!",
            hashtags=("#PipoAndFriends", "#WinterSharing", "#Shorts"),
        ),
    ),
}


def build_variant_draft(
    spec: MockScriptSpec,
    format_id: str,
    language: str,
    bible: CharacterBible,
) -> ScriptDraft:
    """Convert a compact TEST_MOCK_VARIANTS spec into a validated ScriptDraft."""
    scenes: list[SceneLine] = []
    for idx, sc in enumerate(spec.scenes, start=1):
        char = bible.get_character(sc.speaker_id)
        visual_prompt = (
            f"{char.fixed_image_prompt}, {sc.setting}, {sc.action}, "
            f"{bible.art_style.prompt_suffix}"
        )
        scenes.append(
            SceneLine(
                scene_number=idx,
                speaker_id=char.id,
                speaker_name=char.name,
                line=sc.line,
                on_screen_caption=sc.caption,
                visual_prompt=visual_prompt,
                action_hint=sc.action,
                motion_effect=sc.motion,  # type: ignore[arg-type]
            )
        )
    return ScriptDraft(
        title=spec.title,
        format_id=format_id,
        language=language,
        hook=spec.hook,
        hook_type=spec.hook_type,
        scenes=scenes,
        lesson_or_fact=spec.lesson_or_fact,
        description=spec.description,
        hashtags=list(spec.hashtags),
        estimated_duration_sec=42.0,
    )
