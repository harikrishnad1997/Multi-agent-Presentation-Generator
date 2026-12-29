"""User comments that edit a deck.

A comment is free text, optionally aimed at one slide:

    Slide 5: shorten the bullets to one line each
    overall: add a timeline chart to the history slide
    Drop slide 12, it repeats slide 9.

Comments arrive as `--comments "..."` (one per line) or a JSON file
(`--comments-file comments.json`):
    {"comments": [{"slide": 5, "comment": "..."}, {"slide": null, "comment": "..."}]}
or simply: ["Slide 5: ...", "overall: ..."]

Two uses:
1. On a fresh build (`--comments`), the comments are applied as an
   extra editor pass after the normal pipeline, before compiling.
2. On an existing deck (`--edit deck.json --comments ...`), see
   edit_existing: slides a comment names are the only ones sent to the
   model, drops / chart removals are done in code, and references and
   sourced images are carried over.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .charts import validate_chart
from .graph import (
    _TITLE_STOPWORDS, _chat_json, _fill_briefs, _is_ending, _is_references, add_references, edit_deck,
    norm_title_key, write_one_slide,
)
from .llm import get_llm
from .models import Deck, Outline, SlideContent


def parse_comments(text: str | None = None, path: str | None = None) -> list[dict]:
    """Return a list of {"slide": int|None, "comment": str}."""
    raw: str
    if path:
        raw = Path(path).read_text(encoding="utf-8")
    else:
        raw = text or ""
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith("{") or raw.startswith("["):
        try:
            data = json.loads(raw)
            items = data.get("comments", data) if isinstance(data, dict) else data
            out = []
            for item in items:
                if isinstance(item, str):
                    out.append(_parse_line(item))
                else:
                    out.append({"slide": item.get("slide"), "comment": str(item.get("comment", ""))})
            return [c for c in out if c["comment"]]
        except json.JSONDecodeError:
            pass  # fall through to plain-text parsing
    return [_parse_line(line) for line in raw.splitlines() if line.strip()]


def _parse_line(line: str) -> dict:
    line = line.strip()
    match = re.match(r"(?i)^slide\s+(\d+)\s*[:\-]\s*(.+)$", line)
    if match:
        return {"slide": int(match.group(1)), "comment": match.group(2).strip()}
    if line.lower().startswith("overall:"):
        return {"slide": None, "comment": line[len("overall:"):].strip()}
    return {"slide": None, "comment": line}


# ------------------------------------------------ reading a comment's intent
_NUMBERS = r"\d+(?:\s*(?:,\s*and|,|and|&|-|to|through)\s*\d+)*"
_REMOVE = r"(?<!not )(?<!n't )(?<!never )\b(?:drop|remove|delete|get rid of|take out)\s+"
# What may follow "drop slide 3" for it to mean the slide itself: not
# "drop slide 3's chart" or "remove slide 3 bullets".
_AFTER_DROP = re.compile(
    r"\s*(?:$|[,.;:!?()-]|(?:from|because|since|as|it|and|then|please|entirely|completely|altogether|too|also|but)\b)", re.I)
# A bare verb needs an ending after it: 'delete and rewrite the bullets' is an edit.
_DROP_THIS = re.compile(
    r"^(?:please\s+)?(?:drop|remove|delete)(?:"
    r"\s+(?:it|this slide|the slide|this one|this|the (?:whole|entire) slide)(?:\s+(?:entirely|completely|please))?"
    r"(?=\s*(?:$|[,.;:!-])|\s+(?:because|since|as|and)\b)"
    r"|(?=\s*(?:$|[,.;!])|\s+(?:because|since)\b))", re.I)
_CHART = r"(?:charts?|graphs?|plots?|visuals?|diagrams?)"
_IMAGE = r"(?:images?|pictures?|photos?)"
_EVERY_SLIDE = re.compile(
    r"\b(?:all|every|each|other|remaining)\s+(?:the\s+|other\s+)*slides?\b|\b(?:whole|entire)\s+(?:deck|presentation)\b"
    r"|\b(?:others|throughout|overall|the rest)\b", re.I)
_EXCEPT = re.compile(r"\b(?:except|apart from|other than|but not|keep)\b", re.I)
_ADD_SLIDE = re.compile(
    r"\b(?:add|insert|create|include)\s+(?P<words>(?:(?!(?:to|on|in|from|of|for|the|this|that|at|into)\b)[\w'-]+\s+){0,5})slides?\b",
    re.I)
_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}


def _plain(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")


def _expand(numbers: str) -> set[int]:
    """'3, 5 and 7-9' -> {3, 5, 7, 8, 9}"""
    out = {int(n) for n in re.findall(r"\d+", numbers)}
    for a, b in re.findall(r"(\d+)\s*(?:-|to|through)\s*(\d+)", numbers):
        out.update(range(int(a), min(int(b), int(a) + 100) + 1))
    return out


def _mentioned(text: str) -> set[int]:
    """Slide numbers named in the text. After a singular 'slide' only the
    first number counts ('slide 3, 2 bullets'), unless the list ends there."""
    out: set[int] = set()
    for m in re.finditer(rf"\bslide(s?)\s+({_NUMBERS})", text, re.I):
        listed = m.group(1) or re.match(r"\s*(?:$|[.;:!?])", text[m.end():])
        out |= _expand(m.group(2)) if listed else {int(re.match(r"\d+", m.group(2)).group())}
    return out


def _is_reason(rest: str) -> bool:
    """True when nothing but a reason follows a drop ('..., it repeats slide 9')."""
    rest = rest.strip(" ,.;:!?()-")
    return not rest or (bool(re.match(r"(?:it|because|since|as|which|this|please|entirely|completely|altogether|from)\b", rest, re.I))
                        and not re.search(r"\b(?:and|then|also|but)\b", rest, re.I))


def find_drops(text: str, slide: int | None, slides: list[SlideContent]) -> tuple[set[int], bool]:
    """(slide numbers the comment asks to drop, whether that is all it asks).

    Only a request to drop the slide itself counts: 'Slide 5: drop 2
    bullets' used to delete slide 2, and 'Remove slide 3' was not
    recognised at all."""
    text = _plain(text)
    if slide is not None:
        m = _DROP_THIS.match(text)
        if m:
            return {slide}, _is_reason(text[m.end():])
    found: set[int] = set()
    left, end = [], 0
    for m in re.finditer(rf"{_REMOVE}(?:the\s+)?slides?\s+({_NUMBERS})(?!\d)", text, re.I):
        if _AFTER_DROP.match(text[m.end():]):
            found |= _expand(m.group(1))
            left.append(text[end:m.start()])
            end = m.end()
    if found:
        left.append(text[end:])
        return found, all(_is_reason(re.sub(r"^\W*(?:and|then|also|please)\b|\b(?:and|then|also|please)\W*$", "", part.strip()))
                          for part in left)
    # By title: 'remove the pricing slide', 'delete the slide about pricing'.
    m = (re.search(rf"{_REMOVE}(?:the\s+)?slides?\s+(?:about|on|titled|called|for)\s+(.+?)(?=$|[,.;:!?])", text, re.I)
         or re.search(rf"{_REMOVE}(?:the\s+)?((?:(?!(?:from|on|in|to|and)\b)[\w'-]+\s+)+?)slides?\b(?=\s*(?:$|[,.;:!?-]))", text, re.I))
    if m:
        wanted = set(re.findall(r"[a-z0-9]+", m.group(1).lower())) - _TITLE_STOPWORDS
        hits = [s for s in slides if wanted and wanted <= set(re.findall(r"[a-z0-9]+", s.title.lower()))]
        if len(hits) == 1 or (hits and all(_is_references(s) for s in hits)):
            return {s.number for s in hits}, not text[:m.start()].strip(" ,.") and _is_reason(text[m.end():])
    return set(), False


def _find_removal(text: str, noun: str) -> tuple[bool, bool]:
    """(asks to remove the slide's chart/image, whether that is all it asks)."""
    text = _plain(text)
    other = rf"(?:{_CHART}|{_IMAGE})"
    m = re.search(
        rf"{_REMOVE}(?:(?:the|this|that|its|any|all|both|every)\s+)*(?:(?:bar|line|pie|existing|current)\s+)?"
        rf"(?:{other}\s+and\s+(?:the\s+)?)?{noun}\b(?:\s+and\s+(?:the\s+)?{other}\b)?"
        r"(?!'s|\s+(?:titles?|labels?|legends?|captions?|ax[ei]s|colou?rs?|notes?|source)\b)", text, re.I)
    if not m or re.search(r"\b(?:replace|instead|swap)\b", text, re.I):
        return False, False
    rest = re.sub(rf"^\s+(?:from|on|in|of)\s+(?:it|this slide|the slide|all slides|every slide|the (?:deck|presentation)|slides?\s+{_NUMBERS})\b",
                  "", text[m.end():], flags=re.I)
    return True, not (text[:m.start()].replace("please", "").strip(" ,.") + rest.strip(" ,.!"))


def find_add(text: str) -> int:
    """How many new slides the comment asks for (0 = none). 'Add a
    timeline chart to the history slide' is not one."""
    m = _ADD_SLIDE.search(_plain(text))
    if not m:
        return 0
    return next((_COUNTS[w] for w in m.group("words").lower().split() if w in _COUNTS), 1)


def _bullet_count_hint(text: str, slides: list[SlideContent]) -> str:
    """Spell out the result of 'drop 2 bullets': the model often removes
    one of four when left to do the subtraction, even at temperature 0."""
    m = re.search(rf"{_REMOVE}(?:the\s+)?(?:(?:last|first)\s+)?(\d+|two|three|four|five)\s+(?:[\w-]+\s+)?(?:bullets?|points?)\b", text, re.I)
    if not m:
        return ""
    count = _COUNTS.get(m.group(1).lower()) or int(m.group(1))
    return "".join(f" (slide {s.number} has {len(s.bullets)} bullets, so return exactly {len(s.bullets) - count})"
                   for s in slides if 0 < count < len(s.bullets))


def _add_topic(text: str) -> str:
    m = re.search(r"\bslides?\s+(?:about|on|for|covering)\s+(.+)", text, re.I)
    return (m.group(1) if m else text).strip(" .")


def _new_slides(llm, comment: str, count: int, topic: str, deck_title: str, outline: Outline,
                existing: list[SlideContent], prev_title: str, next_title: str, model: str | None,
                source_material: str = "") -> list[SlideContent]:
    """Plan and write the slide(s) a comment asks for."""
    briefs = _fill_briefs(llm, topic, deck_title, [s.title for s in existing], count, len(existing) + 1,
                          source_text=source_material, request=comment)
    out = []
    for brief in briefs:
        brief.brief = f"{brief.brief} (Requested by the user: {comment})"
        if re.search(rf"\b{_CHART}\b", comment, re.I):
            brief.has_visual, brief.visual_hint = True, comment
        out.append(write_one_slide(brief, outline, prev_title, next_title, model, source_text=source_material))
        prev_title = brief.title
    return out


def apply_comments(deck: Deck, outline: Outline, comments: list[dict],
                   model: str | None, topic: str = "", source_material: str = "") -> Deck:
    """Apply comments during a fresh build, via the Flow Editor.

    Slide numbers are resolved against the ORIGINAL deck first (adding or
    dropping a slide must not shift the target). Drops, adds and chart
    removals happen before the editor runs, so it never has to guess. For
    a finished deck use edit_existing instead."""
    if not comments:
        return deck
    llm = get_llm(model)
    slides = sorted(deck.slides, key=lambda s: s.number)
    by_number = {s.number: s for s in slides}
    topic_words = set(re.findall(r"[a-z0-9]+", (topic or deck.title).lower()))

    # 1) Resolve numbered comments to titles; collect drops and chart removals.
    resolved: list[str] = []
    drop_numbers: set[int] = set()
    adds: list[tuple[str, int]] = []
    for c in comments:
        n, comment = c.get("slide"), c["comment"]
        drop_numbers |= find_drops(comment, n, slides)[0] & set(by_number)
        if _find_removal(comment, _CHART)[0] and not _EXCEPT.search(comment):
            for number in ({n} if n is not None else _mentioned(comment)) & set(by_number):
                by_number[number].chart = None
        if n in by_number:
            comment = f"the slide titled '{by_number[n].title}' (was slide {n}): {comment}"
        elif find_add(comment):
            adds.append((comment, find_add(comment)))
        resolved.append(comment)
    dropped_titles = {by_number[n].title.strip().lower() for n in drop_numbers}

    # 2) Deterministic drop on the original numbering.
    slides = [s for s in slides if s.number not in drop_numbers]

    # 3) Adds, before the ending. A slide the deck already has is edited instead.
    for comment, count in adds:
        keys = {norm_title_key(s.title, topic_words): s for s in slides}
        hit = keys.get(norm_title_key(_add_topic(comment), topic_words))
        if hit is not None:
            resolved.append(f"the slide titled '{hit.title}': cover this too — {comment}")
            continue
        try:
            at = len(slides) - 1 if slides and _is_ending(slides[-1].title) else len(slides)
            new = _new_slides(llm, comment, count, topic or deck.title, deck.title, outline, slides,
                              slides[at - 1].title if at else "", slides[at].title if at < len(slides) else "",
                              model, source_material)
            slides[at:at] = [s for s in new if norm_title_key(s.title, topic_words) not in keys]
        except Exception:  # noqa: BLE001 - a failed add must not lose the build
            pass
    for i, s in enumerate(slides, start=1):
        s.number = i

    # 4) Everything goes to the editor as instructions.
    text = "\n".join(f"- Whole deck: {c}" for c in resolved)
    edited = edit_deck(
        outline, slides, model,
        review_issues=f"User comments — apply every one that names a slide in this chunk, and every whole-deck comment:\n{text}",
        topic=topic or deck.title,
        num_slides=len(slides),
        source_material=source_material,
    )
    # 5) A dropped slide must stay dropped even if the editor's fill
    # re-added a slide with the same title.
    kept = [s for s in edited.slides if s.title.strip().lower() not in dropped_titles]
    for i, s in enumerate(kept, start=1):
        s.number = i
    return Deck(title=edited.title, slides=kept)


# -------------------------------------------------- editing a finished deck
_EDIT_BATCH = 6
_EDIT_SYSTEM = (
    "You edit slides of a finished presentation on the user's request. Output JSON only, no other text. "
    "Schema: {\"slides\": [{\"number\": int, \"title\": str, \"bullets\": [str], \"notes\": str, "
    "\"chart\": {\"chart_type\": \"bar|line|pie\", \"title\": str, \"x_label\": str, \"y_label\": str, "
    "\"labels\": [str], \"values\": [number], \"source_note\": str} | null}]}. "
    "Make only the changes the user asks for and copy everything else exactly. "
    "Return every slide you are given, with its number unchanged, even if it needs no change; leave a slide out "
    "only if the user asks to remove or merge it. To reorder slides, return them in the new order, numbers unchanged. "
    "Never add a slide: requested new slides are added separately. "
    "Bullets are plain text, no LaTeX, no markdown. "
    "Never invent or alter numeric values unless the user supplied them in the request or source material; when a "
    "requested trend needs missing values, keep the existing ones and say in the notes what data is needed."
)


def _edit_batch(llm, batch: list[SlideContent], rest: list[SlideContent], text: str, context: str,
                source_material: str, may_drop: bool, reorder: bool, chart_talk: bool,
                chart_null_ok: bool) -> list[SlideContent]:
    fields = {"number", "title", "bullets", "notes", "chart"}
    user = "User request:\n" + text
    if context:
        user += ("\n\nEarlier conversation, only to understand what the request refers to. Those requests are "
                 "already done, do not apply them again:\n" + context)
    if source_material:
        user += "\n\nSource material for this revision (ground factual changes in it, never invent):\n" + source_material
    if rest:
        user += "\n\nOther slides, for reference only (do not return them):\n" + "\n".join(
            f"Slide {s.number}: {s.title} — " + " | ".join(s.bullets) for s in rest)
    user += "\n\nSlides to edit:\n" + json.dumps([s.model_dump(include=fields) for s in batch], ensure_ascii=False)
    replies = [SlideContent.model_validate(s) for s in _chat_json(llm, _EDIT_SYSTEM, user).get("slides", [])]

    # Pair replies with the slides sent: by title, then by number (a retitled slide).
    pairs: dict[int, SlideContent] = {}
    left = list(replies)
    for match in (lambda o, r: o.title.strip().lower() == r.title.strip().lower(), lambda o, r: o.number == r.number):
        for old in batch:
            hit = None if old.number in pairs else next((r for r in left if match(old, r)), None)
            if hit is not None:
                pairs[old.number] = hit
                left = [r for r in left if r is not hit]
    if not pairs:
        raise RuntimeError("The editor returned none of the slides it was asked to edit.")

    out: list[SlideContent] = []
    for old in batch:
        new = pairs.get(old.number)
        if new is None:
            if not may_drop:
                out.append(old)  # nobody asked for this slide to go
            continue
        chart = new.chart if new.chart is not None and not validate_chart(new.chart) else None
        if chart is None:
            chart = None if new.chart is None and chart_null_ok else old.chart
        elif old.chart is None and not chart_talk:
            chart = None  # unrequested chart
        elif old.chart is not None:
            for name in ("title", "x_label", "y_label", "source_note"):
                if not getattr(chart, name):
                    setattr(chart, name, getattr(old.chart, name))
        # A copy of the old slide keeps what the model never sees (image, attribution).
        out.append(old.model_copy(update={
            "title": new.title.strip() or old.title, "bullets": new.bullets or old.bullets,
            "notes": new.notes or old.notes, "chart": chart,
        }))
    if reorder:
        order = {number: replies.index(reply) for number, reply in pairs.items()}
        out.sort(key=lambda s: order.get(s.number, len(replies)))
    return out


def edit_existing(deck: Deck, outline: Outline, comments: list[dict], model: str | None,
                  source_material: str = "", context: str = "") -> Deck:
    """Apply user comments to a finished deck, changing nothing else.

    Every slide number means the deck as the user sees it, throughout.
    What can be done in code is (drops, chart and image removal, placing
    new slides); the model only sees slides a comment is about. Slides are
    never deduped or refilled here: the build's editor did both, so a
    removed slide came back as an unrelated one. Failures raise, so a
    request that was not applied is never reported as done.
    context: earlier chat, background for the model and never parsed as
    comments (replaying it re-ran old drops)."""
    slides = [s.model_copy(deep=True) for s in sorted(deck.slides, key=lambda s: s.number)]
    by_number = {s.number: s for s in slides}
    known = set(by_number)
    content = {s.number for s in slides if not _is_references(s)}
    drops: set[int] = set()
    targets: set[int] = set()
    adds: list[tuple[str, int, tuple[str, int] | None]] = []  # request, how many, where
    topic_words = set(re.findall(r"[a-z0-9]+", deck.title.lower()))
    titles = {norm_title_key(s.title, topic_words): s for s in slides if not _is_references(s)}
    for_editor: list[str] = []
    may_drop = reorder = chart_talk = chart_null_ok = False

    for c in comments:
        n, comment = c.get("slide"), c["comment"]
        text = _plain(comment)
        named = _mentioned(text) | ({n} if n is not None else set())
        if named - known:
            missing = ", ".join(str(x) for x in sorted(named - known))
            raise ValueError(f"This deck has no slide {missing} (slides are numbered 1-{max(known, default=0)}).")
        line = f"- {f'Slide {n}: ' if n is not None else ''}{comment}"
        count = find_add(text)
        if count:
            hit = titles.get(norm_title_key(_add_topic(text), topic_words))
            if hit is not None:
                targets.add(hit.number)
                for_editor.append(f"- Slide {hit.number}: cover this too, the deck already has a slide on it: {comment}")
                continue
            m = re.search(r"\b(after|before)\s+slide\s+(\d+)", text, re.I)
            place = (m.group(1).lower(), int(m.group(2))) if m else None
            if place is None and n is not None:
                place = ("before" if re.search(r"\bbefore\b", text, re.I) else "after", n)
            adds.append((comment, count, place))
            others = named - ({place[1]} if place else set())
            if others:
                targets |= others
                for_editor.append(line + " (the new slide is already added; do the rest)")
            continue

        dropped, only_drop = find_drops(text, n, slides)
        drops |= dropped
        if only_drop:
            continue
        named -= dropped
        if n in dropped:
            named.discard(n)
        everywhere = not named or bool(_EVERY_SLIDE.search(text))
        done = False
        for noun, attrs in ((_CHART, ("chart", "chart_file")), (_IMAGE, ("image_file", "image_source"))):
            asked, only = _find_removal(text, noun)
            if not asked or _EXCEPT.search(text):
                continue
            plural = re.search(rf"\b(?:all|every|any|both)\b|\b{noun.replace('s?', 's')}\b", text, re.I)
            where = named or (content if plural else set())
            for number in where:
                for attr in attrs:
                    setattr(by_number[number], attr, None)
            done = done or (only and bool(where))
        if done:
            continue
        if re.search(rf"\b{_CHART}\b", text, re.I):
            chart_talk = True
            chart_null_ok = chart_null_ok or bool(re.search(rf"{_REMOVE}|\b(?:without|move|replace)\b|\bno\s+{_CHART}\b", text, re.I))
        about_slides = not re.search(
            rf"\b(?:{_CHART}|{_IMAGE}|bullets?|points?|notes?|titles?|words?|sentences?|lines?)\b", text, re.I)
        if about_slides and not dropped and re.search(
                r"\b(?:drop|remove|delete|cut|merge|combine|consolidate)\b[^.;]*\bslides?\b", text, re.I):
            may_drop = True
        if about_slides and re.search(r"\b(?:move|swap|reorder|rearrange)\b", text, re.I):
            reorder = everywhere = True
        targets |= named
        if everywhere:
            targets |= content
            if re.search(r"\b(?:references?|sources?|citations?|bibliography)\b", text, re.I):
                targets |= known
        line += _bullet_count_hint(text, [by_number[x] for x in sorted(named)])
        for_editor.append(line + (" (the removed slide is already gone; do the rest)" if dropped else ""))

    # Image attributions are re-added from the slides that still have the image.
    image_refs = {s.image_source.strip() for s in deck.slides if s.image_source}
    slides = [s for s in slides if s.number not in drops]
    llm = get_llm(model) if for_editor or adds else None
    # Edits follow instructions rather than write, so they run at 0; new slides
    # keep the default. (The helper backend has no temperature.)
    editor = llm
    if "temperature" in getattr(type(llm), "model_fields", {}):
        editor = llm.model_copy(update={"temperature": 0})

    work = [s for s in slides if s.number in targets]
    edited: dict[int, list[SlideContent]] = {}
    # Reordering and merging need the slides together; other edits don't.
    size = max(1, len(work)) if reorder or may_drop else _EDIT_BATCH
    for start in range(0, len(work), size):
        batch = work[start:start + size]
        numbers = {s.number for s in batch}
        result = _edit_batch(
            editor, batch, [s for s in slides if s.number not in numbers and not _is_references(s)],
            "\n".join(for_editor), context, source_material, may_drop, reorder, chart_talk, chart_null_ok)
        # Results go back into the batch's own positions.
        for i, old in enumerate(batch):
            edited[old.number] = result[i:i + 1]
    slides = [new for s in slides for new in edited.get(s.number, [s])]

    refs = [b for s in slides if _is_references(s) for b in s.bullets if b.strip() not in image_refs]
    # A references slide the user retitled is still one: decide by its original number.
    slides = [s for s in slides if s.number in content]

    for comment, count, place in adds:
        at = len(slides) - 1 if slides and _is_ending(slides[-1].title) else len(slides)
        if place:
            # Counted, not looked up: the anchor itself may just have been dropped.
            at = sum(1 for s in slides if s.number < place[1] + (place[0] == "after"))
        new = _new_slides(llm, comment, count, deck.title, deck.title, outline, slides,
                          slides[at - 1].title if at else "", slides[at].title if at < len(slides) else "",
                          model, source_material)
        if not new:
            raise RuntimeError(f"No slide could be written for: {comment}")
        for s in new:
            # Number it like its neighbour, so a later 'after slide N' still counts right.
            s.number = slides[at - 1].number if at else 0
        slides[at:at] = new

    if not slides:
        raise ValueError("That edit would remove every slide.")
    for i, s in enumerate(slides, start=1):
        s.number = i
    result = Deck(title=deck.title, slides=slides)
    if refs or any(s.image_source for s in slides):
        result = Deck.model_validate(add_references({"deck": result.model_dump(), "references": refs})["deck"])
    return result


def _carry_images(deck: Deck, source_dir: Path, output_dir: Path) -> None:
    """Copy sourced images next to the revised deck; an image whose file
    is gone is cleared, since a missing file fails the LaTeX compile."""
    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    for slide in deck.slides:
        if not slide.image_file:
            continue
        src, dst = (source_dir / slide.image_file).resolve(), (output_dir / slide.image_file).resolve()
        if not (src.is_relative_to(source_dir) and dst.is_relative_to(output_dir) and src.is_file()):
            slide.image_file = slide.image_source = None
        elif src != dst:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def edit_deck_file(deck_path: str, outline_path: str | None = None, comments: str = "",
                   model: str | None = None, author: str = "", institute: str = "",
                   output_dir: str = "out", source_material: str = "", conversation_context: str = "") -> dict:
    """Edit an existing deck file in place (no slide regenerated from
    scratch): load deck.json (+ outline.json if present), apply the
    user's comments, re-render charts + LaTeX, review once, compile.
    Returns the same result dict shape as graph.run()."""
    import json as _json

    from .graph import compile_output, render_deck_charts, review_deck
    from .latex_utils import render_beamer
    from .models import SlideBrief

    deck = Deck.model_validate(_json.loads(Path(deck_path).read_text(encoding="utf-8")))
    if outline_path and Path(outline_path).exists():
        outline = Outline.model_validate(_json.loads(Path(outline_path).read_text(encoding="utf-8")))
    else:
        outline = Outline(
            title=deck.title, audience="", style_guide="",
            slides=[SlideBrief(number=s.number, title=s.title, brief="", key_points=list(s.bullets))
                    for s in deck.slides],
        )
    _carry_images(deck, Path(deck_path).parent, Path(output_dir))
    edited = edit_existing(deck, outline, parse_comments(text=comments), model,
                           source_material=source_material, context=conversation_context.strip())
    edited, chart_count = render_deck_charts(edited, output_dir)
    latex = render_beamer(edited, author, institute)
    review = review_deck(edited, latex, chart_count, model)
    compiled = compile_output({
        "output_dir": output_dir, "latex": latex,
        "deck": edited.model_dump(), "outline": outline.model_dump(),
        "review": review.model_dump(),
    })
    return {
        "deck": edited.model_dump(), "outline": outline.model_dump(),
        "review": review.model_dump(), "chart_count": chart_count,
        "attempts": 1, **compiled,
    }
