"""The Digital Friend's conversation map: a branching script written in plain, natural English.

Every ``Node`` is one short question the friend signs (``say``). The friend signs EVERY word of it
that has a sign, in order (``tokens`` / ``signs`` are worked out from the sentence itself), and the
sentence is shown above its head with the word it is signing highlighted. Small words that ASL
doesn't sign ("are", "do", "to") are shown but not signed. It lists the answers you may give; each
answer is a ``Reply`` with its own reaction and its own next step, so a chat never has to follow one
line: ``how`` -> GOOD leads somewhere different from ``how`` -> BAD. A ``Reply`` with ``next=None``
hands over to a fresh topic from ``STARTERS``.

Answers are word signs, or fingerspelled words. A Reply whose word has no sign (``TIRED``, ``OK``)
only shows up when the player's Settings > Words allows fingerspelling.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_SIGNS = 5            # most words the friend signs in one phrase
MAX_CHOICES = 3          # most answers offered at once

# English word -> the sign the friend makes for it (every value is a word sign the game knows)
GLOSS = {
    "hello": "HELLO", "hi": "HELLO", "please": "PLEASE", "sorry": "SORRY", "yes": "YES", "no": "NO",
    "help": "HELP", "more": "MORE", "eat": "EAT", "drink": "DRINK", "water": "WATER",
    "mother": "MOTHER", "mom": "MOTHER", "father": "FATHER", "dad": "FATHER", "love": "LOVE",
    "friend": "FRIEND", "friends": "FRIEND", "family": "FAMILY", "home": "HOME", "school": "SCHOOL",
    "work": "WORK", "name": "NAME", "what": "WHAT", "where": "WHERE", "who": "WHO", "why": "WHY",
    "how": "HOW", "when": "WHEN", "good": "GOOD", "bad": "BAD", "happy": "HAPPY", "sad": "SAD",
    "want": "WANT", "need": "NEED", "like": "LIKE", "know": "KNOW", "understand": "UNDERSTAND",
    "finish": "FINISH", "again": "AGAIN", "stop": "STOP", "go": "GO", "going": "GO", "come": "COME",
    "bathroom": "BATHROOM", "milk": "MILK", "book": "BOOK", "books": "BOOK", "play": "PLAY",
    "sleep": "SLEEP", "you": "YOU", "me": "ME", "i": "ME", "deaf": "DEAF", "fine": "FINE",
}
PHRASE_GLOSS = {("i", "love", "you"): "I LOVE YOU", ("thank", "you"): "THANK YOU"}
# small words that are shown but not signed (ASL leaves them out)
UNSIGNED = {"are", "is", "am", "do", "does", "did", "to", "the", "a", "an", "or", "and", "of", "at",
            "in", "on", "for", "with", "it", "can", "your", "my", "be", "so", "us"}


@dataclass(frozen=True)
class Token:
    text: str                    # as shown: "school?"
    gloss: str | None            # the sign made for it, or None (a small word, not signed)


def tokens(sentence: str) -> tuple:
    """Split a sentence into shown words, each with the sign made for it (or None)."""
    shown = sentence.split()
    low = [re.sub(r"[^a-z']", "", w.lower()) for w in shown]
    out, i = [], 0
    while i < len(shown):
        for phrase, gloss in PHRASE_GLOSS.items():
            n = len(phrase)
            if tuple(low[i:i + n]) == phrase:
                out.append(Token(" ".join(shown[i:i + n]), gloss))
                i += n
                break
        else:
            out.append(Token(shown[i], GLOSS.get(low[i])))
            i += 1
    return tuple(out)


@dataclass(frozen=True)
class Reply:
    word: str                    # the answer: "GOOD", "THANK YOU", or a spelled word like "TIRED"
    say: str = ""                # the friend's reaction, in natural English
    next: str | None = None      # which Node comes next (None = a fresh topic)


@dataclass(frozen=True)
class Node:
    id: str
    say: str                     # the short question: signed word by word and shown above its head
    replies: tuple               # the Replies you can give
    intro: str = ""              # chat-box text used instead of ``say`` ({name} is filled in)

    @property
    def tokens(self) -> tuple:
        return tokens(self.say)

    @property
    def signs(self) -> tuple:
        return tuple(t.gloss for t in self.tokens if t.gloss)

    @property
    def chat(self) -> str:
        return self.intro or self.say


def R(word, say, nxt=None):
    return Reply(word, say, nxt)


NODES = {n.id: n for n in (
    # --- opening ----------------------------------------------------------------------------
    Node("hello", "Hello!", (
        R("HELLO", "Hello, {name}! It's really nice to meet you.", "how"),
    ), intro="Hi {name}! I'm your Digital Friend. Wave hello back!"),
    Node("how", "How are you?", (
        R("GOOD", "That's wonderful, I'm glad you're doing well!", "good_day"),
        R("HAPPY", "Happy is the best feeling. That makes me smile too!", "good_day"),
        R("FINE", "Fine is fine. Calm days are good days too.", "hub"),
        R("BAD", "Oh no, I'm sorry you're having a bad day.", "bad_day"),
        R("SAD", "I'm sorry you feel sad. I'm glad you're here with me.", "sad_help"),
        R("TIRED", "Sounds like you could use some rest soon.", "sleep_well"),
        R("OK", "Okay is okay. Not every day has to be amazing.", "hub"),
    )),
    # --- a good day -------------------------------------------------------------------------
    Node("good_day", "Do you go to school or work?", (
        R("SCHOOL", "School! I hope you learn something fun today.", "like_school"),
        R("WORK", "Work, nice. I hope it goes smoothly for you.", "like_work"),
        R("HOME", "A day at home sounds relaxing.", "hub"),
    )),
    Node("like_school", "Do you like school?", (
        R("YES", "Nice, learning can be a lot of fun!", "school_friends"),
        R("NO", "School can be tough sometimes. Hang in there!", "bad_day"),
        R("FINE", "Fine is okay. Not every class is exciting.", "hub"),
    )),
    Node("school_friends", "Do you play with friends at school?", (
        R("YES", "Friends make school so much better!", "who_home"),
        R("NO", "That's okay. I'm your friend, and I'm always here.", "who_home"),
    )),
    Node("like_work", "Do you like work?", (
        R("YES", "Love that. Enjoying your work is a real gift!"),
        R("NO", "Some days are tough. Take it one step at a time.", "bad_day"),
        R("FINE", "A fine job is a good job.", "hub"),
    )),
    # --- a rough day ------------------------------------------------------------------------
    Node("bad_day", "Do you need help?", (
        R("YES", "I'm here for you. You can also type to me in the box below.", "sad_help"),
        R("NO", "Okay. Maybe a little practice will cheer you up.", "play_q"),
        R("THANK YOU", "You're welcome! That's what friends are for.", "hub"),
    )),
    Node("sad_help", "Do you want to play with me?", (
        R("YES", "Let's do it. Doing something fun always helps.", "hub"),
        R("NO", "That's okay. We can just stay here and chat.", "who_home"),
        R("PLEASE", "Since you asked so nicely, I'll stay right here with you.", "hub"),
    )),
    # --- what to do -------------------------------------------------------------------------
    Node("hub", "What do you want to do?", (
        R("EAT", "Good idea, a snack sounds great!", "drink_q"),
        R("PLAY", "Fun! I love to play too.", "friends_q"),
        R("SLEEP", "Sleepy? Rest is important.", "sleep_well"),
        R("BOOK", "A good book is a great plan.", "book_q"),
        R("GO", "Going out? That sounds like an adventure.", "where_go"),
    )),
    Node("eat_q", "Do you want to eat?", (
        R("YES", "Then let's get you something tasty!", "drink_q"),
        R("NO", "Not hungry? That's okay.", "drink_q"),
        R("FINISH", "Already finished eating? Nice, full and happy."),
    )),
    Node("drink_q", "Do you want water or milk?", (
        R("WATER", "Water is a great choice. Stay hydrated!"),
        R("MILK", "Milk it is! Good for strong bones."),
        R("NO", "No drink right now? That's fine too."),
    )),
    Node("play_q", "Do you want to play?", (
        R("YES", "Yay, me too! Let's keep chatting and signing.", "friends_q"),
        R("NO", "Maybe later then. I'll be right here."),
        R("PLEASE", "Ooh, you said please. Of course we can play!", "friends_q"),
    )),
    Node("sleep_well", "How did you sleep?", (
        R("GOOD", "Great, you must feel rested!", "hub"),
        R("BAD", "I'm sorry about that. Try to rest a little more tonight."),
        R("TIRED", "Sounds like a snack and a nap are in order.", "eat_q"),
        R("FINE", "Fine is okay. A little more sleep never hurts."),
    )),
    Node("book_q", "Do you like books?", (
        R("YES", "Me too. Stories are the best!"),
        R("NO", "Not a reader? That's okay, there's lots else to enjoy."),
        R("KNOW", "You know a lot of stories? I'd love to hear them one day."),
    )),
    Node("where_go", "Where are you going?", (
        R("HOME", "Home sounds nice and cozy!"),
        R("SCHOOL", "School, got it. Learn lots!"),
        R("WORK", "Work, okay. Good luck today!"),
    )),
    # --- people -----------------------------------------------------------------------------
    Node("who_home", "Who is at home with you?", (
        R("MOTHER", "Your mom must be lovely. Say hi to her for me!", "family_love"),
        R("FATHER", "Say hi to your dad for me!", "family_love"),
        R("FAMILY", "Your whole family. How nice!", "hub"),
        R("FRIEND", "Friends can feel like family.", "family_love"),
        R("MOM", "Mom is home? Lovely. Give her a hug from me!", "family_love"),
        R("DAD", "Dad is there? Nice. Tell him I said hi!", "family_love"),
        R("ME", "Just you? Then it's good to have a friend to chat with.", "friends_q"),
    )),
    Node("family_love", "Do you love your family?", (
        R("YES", "That's lovely. Family is special.", "ily"),
        R("MORE", "Even more than you can say? That's the best kind of love.", "ily"),
        R("NO", "Families can be complicated. I'm glad you have a friend here."),
    )),
    Node("friends_q", "Are you my friend?", (
        R("YES", "Best friends!", "ily"),
        R("NO", "Aww. I'll keep trying to earn it!"),
        R("THANK YOU", "You're welcome. I'm happy to be your friend."),
    )),
    Node("ily", "I love you!", (
        R("I LOVE YOU", "Aww, I love you too, my friend!"),
        R("THANK YOU", "You're welcome! Anytime."),
    ), intro="I love you! There's a special sign for that. Can you sign it back?"),
    # --- helping each other -----------------------------------------------------------------
    Node("help_me", "Please, can you help me?", (
        R("YES", "Thank you so much, you're so kind!"),
        R("NO", "That's okay, I understand."),
        R("SORRY", "No need to be sorry. Thanks for being honest."),
    )),
    Node("understand_q", "Do you understand me?", (
        R("YES", "Great, we understand each other!"),
        R("NO", "Sorry! Let me slow down for you.", "understand_again"),
        R("AGAIN", "Sure, I'll sign it once more.", "understand_again"),
    )),
    Node("understand_again", "Again: do you understand me?", (
        R("YES", "Wonderful. Practice makes it easier!"),
        R("NO", "Don't worry, it gets easier. Keep going!"),
    )),
    Node("thanks_q", "Are you happy?", (
        R("YES", "I'm glad. I'm having fun too!"),
        R("HAPPY", "Happy makes me happy!"),
        R("NO", "Sorry about that. Let's try something different."),
    ), intro="Thank you for chatting with me! Are you happy?"),
)}

# topics the friend can open with when nothing else is following on
STARTERS = ("how", "eat_q", "play_q", "sleep_well", "book_q", "help_me", "understand_q", "friends_q",
            "where_go", "family_love", "hub", "thanks_q", "drink_q", "good_day", "like_school")

# What you might type -> (what the friend says, where that goes). First match wins.
TYPED = (
    (("hello", "hi ", "hey", "good morning", "good evening"), "Hi {name}! Good to see you.", "how"),
    (("how are you", "how r u", "how's it", "hows it", "how are u"),
     "I'm great, thanks for asking! Talking with you is my favourite thing.", "how"),
    (("your name", "who are you", "what are you"),
     "I'm your Digital Friend. I sign, you sign back, and we chat.", None),
    (("thank", "thx"), "Anytime! That's what a friend is for.", None),
    (("bye", "goodbye", "see you", "gtg"), "See you soon! Come back and we'll practise more.", None),
    (("sorry",), "No worries at all.", None),
    (("hungry", "food", "eat", "dinner", "lunch", "breakfast"), "Food sounds good!", "eat_q"),
    (("thirsty", "water", "drink", "milk"), "Staying hydrated is smart.", "drink_q"),
    (("tired", "sleep", "sleepy", "bed", "nap"), "Sounds like you could use some rest.", "sleep_well"),
    (("sad", "bad day", "awful", "terrible", "upset", "cry"), "I'm sorry to hear that.", "bad_day"),
    (("happy", "great", "good", "awesome", "fine", "amazing"), "Glad to hear it!", "good_day"),
    (("school", "class", "homework", "teacher", "exam"), "School keeps your brain busy!", "like_school"),
    (("work", "job", "boss"), "Work can be a lot.", "like_work"),
    (("mom", "mum", "dad", "mother", "father", "family", "parents", "sister", "brother"),
     "Family is special.", "family_love"),
    (("friend", "buddy"), "Friends matter a lot.", "friends_q"),
    (("book", "read", "story"), "Reading is great.", "book_q"),
    (("play", "game", "fun", "bored"), "Fun sounds good to me!", "play_q"),
    (("love", "ily"), "That's sweet!", "ily"),
    (("help", "stuck"), "Sure, I'm happy to help.", "bad_day"),
    (("home", "house"), "Home is the best place to relax.", "hub"),
    (("hard", "difficult", "tough"), "It gets easier fast. Keep your hand steady and slow.", None),
    (("easy", "boring"), "Easy? Let's see how you do with the next one.", None),
    (("what", "understand", "confused", "again"), "No problem, let's go through it again.", "understand_q"),
)

PRAISE = ("Nice one, {name}!", "Yes! That's it.", "Perfect, you got it.", "Great signing!",
          "Spot on!", "You're getting good at this.", "Smooth!")
RETRY = ("No worries, that one is tricky. Let's try another.", "That's okay! New question coming up.",
         "Skipping is fine. Here's a different one.")
BRIDGES = ("Let me ask you something else.", "Okay, here's another one.", "Here's a new question.",
           "I'm curious about something.", "Let's talk about something new.")


def check() -> list:
    """Problems in the script (for the tests): unknown node ids, too many signs, words that never get
    signed, empty replies."""
    bad = []
    for node in NODES.values():
        if not 1 <= len(node.signs) <= MAX_SIGNS:
            bad.append(f"{node.id}: {len(node.signs)} signs")
        for t in node.tokens:
            word = re.sub(r"[^a-z']", "", t.text.lower())
            if t.gloss is None and word not in UNSIGNED:
                bad.append(f"{node.id}: {t.text!r} is neither signed nor a small word")
        if not node.replies:
            bad.append(f"{node.id}: no replies")
        for rep in node.replies:
            if rep.next is not None and rep.next not in NODES:
                bad.append(f"{node.id}/{rep.word}: unknown next {rep.next!r}")
            if not rep.say:
                bad.append(f"{node.id}/{rep.word}: no reaction")
    for sid in STARTERS:
        if sid not in NODES:
            bad.append(f"unknown starter {sid!r}")
    for _, _, nxt in TYPED:
        if nxt is not None and nxt not in NODES:
            bad.append(f"typed: unknown next {nxt!r}")
    return bad
