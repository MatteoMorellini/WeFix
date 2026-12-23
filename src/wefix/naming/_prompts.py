"""Requests sent to the language model (paper Supp. Tabs. 4 and 5)."""

from __future__ import annotations

from enum import StrEnum, auto

_RULES = (
    "Each {item} is a single sentence of at most 25 words. Output one {item} per line, "
    "numbered 1 to {count}, with no other text."
)
_NAME_RULES = (
    "Each name is at most 6 words. Output one name per line, numbered 1 to {count}, "
    "with no other text."
)


class PROMPT(StrEnum):
    """Description requests of Supp. Tab. 12; the method uses SCENE."""

    SCENE = auto()
    PHOTOGRAPH = auto()
    SUBJECT = auto()
    WEB_CAPTION = auto()
    CUPL = auto()
    DESCRIPTORS = auto()
    APPEARANCE = auto()
    SPURIOUS_CONTEXT = auto()

    def build(self, class_name: str, count: int) -> str:
        """User message asking for ``count`` numbered one-sentence descriptions."""
        y = with_article(class_name)
        item = "caption" if self is PROMPT.WEB_CAPTION else "description"
        rules = _RULES.format(item=item, count=count)
        return _REQUESTS[self].format(y=y, count=count) + " " + rules


_REQUESTS: dict[PROMPT, str] = {
    PROMPT.SCENE: (
        "Consider {y}. Give {count} varied descriptions of a scene in which {y} is present."
    ),
    PROMPT.PHOTOGRAPH: ("Consider {y}. Give {count} varied descriptions of a photograph of {y}."),
    PROMPT.SUBJECT: "Consider {y}. Give {count} varied descriptions of {y}.",
    PROMPT.WEB_CAPTION: (
        "Write {count} different captions for photographs of {y}, in the style of image "
        "captions found on the web, describing what each photograph shows."
    ),
    PROMPT.CUPL: "Consider {y}. Give {count} varied descriptions of what {y} looks like.",
    PROMPT.DESCRIPTORS: (
        "What are useful visual features for distinguishing {y} in a photo? Give {count} "
        "varied descriptions, each of a different feature."
    ),
    PROMPT.APPEARANCE: (
        "Consider {y}. Give {count} varied descriptions of what {y} itself looks like: its "
        "appearance and visible features, without describing its surroundings or background."
    ),
    PROMPT.SPURIOUS_CONTEXT: (
        "Consider {y}. Give {count} varied descriptions of a scene in which {y} is present, "
        "each including a background, setting or object that often appears with {y} in "
        "photographs but is not part of {y} itself."
    ),
}


def with_article(class_name: str) -> str:
    """``a waterbird``, ``an urban car``."""
    return f"{'an' if class_name[0].lower() in 'aeiou' else 'a'} {class_name}"


class NAME_REQUEST(StrEnum):
    """Ways of asking for subclass names (Supp. Tab. 5)."""

    DIRECT = auto()
    SHARED_KIND = auto()
    ANCHORED = auto()


class NamePrompt:
    """Requests for the kind shared by all classes and for subclass names."""

    @staticmethod
    def shared_kind(class_names: tuple[str, ...]) -> str:
        """First step: what both classes are, e.g. ``type of bird``."""
        labels = " and ".join(f"'{name}'" for name in class_names)
        return (
            f"An image classifier separates photographs into {len(class_names)} classes, "
            f"labelled {labels}. What do these classes have in common? Give the shortest "
            "noun phrase naming the kind of thing that every class is. Output the phrase on "
            "one line numbered 1, with no other text."
        )

    @staticmethod
    def kinds(subject: str, count: int) -> str:
        """List kinds of a class (direct) or of the shared phrase (shared kind)."""
        return (
            f"List {count} different kinds of {subject}: specific types, varieties or "
            "examples, each given by its common name. " + _NAME_RULES.format(count=count)
        )

    @staticmethod
    def anchored(subject: str, class_name: str, count: int) -> str:
        """List kinds of the shared phrase that belong to one class."""
        return (
            f"List {count} different kinds of {subject} for the class '{class_name}': "
            f"specific types, varieties or examples, each naming the {subject} itself by its "
            "common name, not places, uses or people associated with it. "
            + _NAME_RULES.format(count=count)
        )
