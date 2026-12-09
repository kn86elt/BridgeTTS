"""Irodori-TTS v5 acting-tag vocabulary and text helpers."""

import re


SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")

ACTING_ITEMS = [
    {"tag": "calm", "ja": "落ち着いて", "kind": "delivery", "group": "平常", "emoji": None, "prompt": True},
    {"tag": "gentle", "ja": "穏やかに", "kind": "delivery", "group": "平常", "emoji": None, "prompt": True},
    {"tag": "serious", "ja": "真剣に", "kind": "delivery", "group": "平常", "emoji": None, "prompt": True},
    {"tag": "playful", "ja": "おどけて", "kind": "delivery", "group": "平常", "emoji": None, "prompt": True},
    {"tag": "cheerful", "ja": "楽しげ", "kind": "delivery", "group": "喜・楽", "emoji": "😊", "prompt": True},
    {"tag": "delighted", "ja": "喜び", "kind": "delivery", "group": "喜・楽", "emoji": "😆", "prompt": True},
    {"tag": "relieved", "ja": "安堵・満足", "kind": "delivery", "group": "喜・楽", "emoji": "😌", "prompt": True},
    {"tag": "tearful", "ja": "泣き・嗚咽", "kind": "delivery", "group": "哀", "emoji": "😭", "prompt": True},
    {"tag": "trembling", "ja": "震え声・自信なげ", "kind": "delivery", "group": "哀", "emoji": "🥺", "prompt": True},
    {"tag": "worried", "ja": "心配そう", "kind": "delivery", "group": "哀", "emoji": "😟", "prompt": True},
    {"tag": "pained", "ja": "苦しげ", "kind": "delivery", "group": "哀", "emoji": "😖", "prompt": True},
    {"tag": "angry", "ja": "怒り・拗ね", "kind": "delivery", "group": "怒・不満", "emoji": "😠", "prompt": True},
    {"tag": "exasperated", "ja": "呆れ", "kind": "delivery", "group": "怒・不満", "emoji": "🙄", "prompt": True},
    {"tag": "surprised", "ja": "驚き", "kind": "delivery", "group": "驚・動揺", "emoji": "😲", "prompt": True},
    {"tag": "screaming", "ja": "悲鳴", "kind": "delivery", "group": "驚・動揺", "emoji": "😱", "prompt": True},
    {"tag": "flustered", "ja": "慌て・どもり", "kind": "delivery", "group": "驚・動揺", "emoji": "😰", "prompt": True},
    {"tag": "shy", "ja": "照れ・恥ずかしさ", "kind": "delivery", "group": "驚・動揺", "emoji": "🫣", "prompt": True},
    {"tag": "teasing", "ja": "からかい・甘え", "kind": "delivery", "group": "甘え・その他", "emoji": "😏", "prompt": True},
    {"tag": "tender", "ja": "優しく", "kind": "delivery", "group": "甘え・その他", "emoji": "🫶", "prompt": True},
    {"tag": "pleading", "ja": "懇願", "kind": "delivery", "group": "甘え・その他", "emoji": "🙏", "prompt": True},
    {"tag": "pondering", "ja": "疑問・考え込み", "kind": "delivery", "group": "甘え・その他", "emoji": "🤔", "prompt": True},
    {"tag": "sleepy", "ja": "眠そう", "kind": "delivery", "group": "声の状態", "emoji": "😪", "prompt": True},
    {"tag": "slurred", "ja": "酔い", "kind": "delivery", "group": "声の状態", "emoji": "🥴", "prompt": True},
    {"tag": "muffled", "ja": "くぐもった声", "kind": "delivery", "group": "声の状態", "emoji": "🤐", "prompt": True},
    {"tag": "smug", "ja": "得意げ", "kind": "delivery", "group": None, "emoji": "😎", "prompt": False},
    {"tag": "firm", "ja": "力強く", "kind": "delivery", "group": None, "emoji": "💪", "prompt": False},
    {"tag": "calm narration", "ja": "朗読", "kind": "delivery", "group": None, "emoji": "📖", "prompt": False},
    {"tag": "mumbled", "ja": "寝言", "kind": "delivery", "group": None, "emoji": "😴", "prompt": False},
    {"tag": "pause", "ja": "間・沈黙", "kind": "event", "group": None, "emoji": "⏸️", "prompt": True, "place": "here"},
    {"tag": "breathy sigh", "ja": "ため息", "kind": "event", "group": None, "emoji": "😮‍💨", "prompt": True, "place": "here"},
    {"tag": "sharp gasp", "ja": "息をのむ", "kind": "event", "group": None, "emoji": "😮", "prompt": True, "place": "start"},
    {"tag": "soft breathy giggle", "ja": "含み笑い", "kind": "event", "group": None, "emoji": "🤭", "prompt": True, "place": "here"},
    {"tag": "panting", "ja": "荒い息", "kind": "event", "group": None, "emoji": "🌬️", "prompt": True, "place": "here"},
    {"tag": "strained moan", "ja": "喘ぎ・うめき", "kind": "event", "group": None, "emoji": "🥵", "prompt": True, "place": "here"},
    {"tag": "lip smack", "ja": "リップノイズ", "kind": "event", "group": None, "emoji": "💋", "prompt": True, "place": "here"},
    {"tag": "wet mouth sounds", "ja": "舐める音", "kind": "event", "group": None, "emoji": "👅", "prompt": True, "place": "here"},
    {"tag": "soft hum", "ja": "鼻歌", "kind": "event", "group": None, "emoji": "🎵", "prompt": True, "place": "here"},
    {"tag": "irritated tongue click", "ja": "舌打ち", "kind": "event", "group": None, "emoji": "😒", "prompt": False, "place": "here"},
    {"tag": "yawning", "ja": "あくび", "kind": "event", "group": None, "emoji": "🥱", "prompt": False, "place": "here"},
    {"tag": "audible gulp", "ja": "唾を飲む", "kind": "event", "group": None, "emoji": "🥤", "prompt": False, "place": "here"},
    {"tag": "coughing", "ja": "咳・くしゃみ", "kind": "event", "group": None, "emoji": "🤧", "prompt": False, "place": "here"},
    {"tag": "soft closed-mouth hum", "ja": "相槌", "kind": "event", "group": None, "emoji": "👌", "prompt": False, "place": "here"},
    {"tag": "sniff", "ja": "嗅ぐ音", "kind": "event", "group": None, "emoji": "👃", "prompt": False, "place": "here"},
    {"tag": "whisper", "ja": "囁き", "kind": "scope", "group": None, "emoji": "👂", "prompt": True},
    {"tag": "fast", "ja": "早口", "kind": "scope", "group": None, "emoji": "⏩", "prompt": True},
    {"tag": "slow", "ja": "ゆっくり", "kind": "scope", "group": None, "emoji": "🐢", "prompt": True},
    {"tag": "emphasis", "ja": "一語の強調", "kind": "scope", "group": None, "emoji": None, "prompt": True},
    {"tag": "forceful", "ja": "勢いよく", "kind": "scope", "group": None, "emoji": "💥", "prompt": False},
    {"tag": "soft", "ja": "やわらかく", "kind": "scope", "group": None, "emoji": None, "prompt": False},
    {"tag": "stress", "ja": "一語に強い強勢", "kind": "scope", "group": None, "emoji": None, "prompt": False},
    {"tag": None, "ja": "エコー", "kind": "none", "group": None, "emoji": "📢", "prompt": False},
    {"tag": None, "ja": "電話越し", "kind": "none", "group": None, "emoji": "📞", "prompt": False},
]

_GROUP_ORDER = ("平常", "喜・楽", "哀", "怒・不満", "驚・動揺", "甘え・その他", "声の状態")
_BRACKET_BODY = re.compile(r"^[A-Za-z][A-Za-z ,'-]{0,59}$")
_SCOPE_PATTERN = "|".join(re.escape(tag) for tag in SCOPED_TAGS)
_SCOPE_MARKUP = re.compile(r"<(/?)(" + _SCOPE_PATTERN + r")>", re.IGNORECASE)
_ANY_ANGLE_MARKUP = re.compile(r"<(/?)([A-Za-z][^<>]*?)>")
_WHISPER_CONFLICT = re.compile(r"</?(?:whisper|forceful)>", re.IGNORECASE)
_EVENT_WORDS = set("""pause breath breaths inhale inhalation exhale exhalation sigh gasp gasps chuckle giggle laugh laughing sob sniffle sniff hum moan groan grunt whimper yawn yawning cough coughing gulp swallow click smack sound sounds panting hesitation intake scoff""".split())
_REMOVABLE_EMOJI_MARKERS = "\ufe0f\u200d\u20e3"
_KNOWN_EMOJI_ITEMS = sorted(
    (item for item in ACTING_ITEMS if item["emoji"]),
    key=lambda item: len(item["emoji"].replace("\ufe0f", "")),
    reverse=True,
)
_KNOWN_TAGS = {item["tag"] for item in ACTING_ITEMS if item["tag"] is not None}
_EVENT_TAGS = {item["tag"] for item in ACTING_ITEMS if item["kind"] == "event"}
_NON_SCOPE_TAGS = {
    item["tag"] for item in ACTING_ITEMS
    if item["tag"] is not None and item["kind"] in ("delivery", "event")
}


def _angle_known_tag(match: re.Match) -> str | None:
    """`<soft breathy giggle>` のように、表の話し方・音のタグを < > で書いたものを [ ] の形にする。

    `_ANY_ANGLE_MARKUP` の一致を受け取る。中身のコンマ区切りがすべて表の話し方・音のタグなら
    開きは `[tag]`、閉じは空文字列を返す。それ以外（囲むタグ7種・表にない語）は None。
    """
    body = match.group(2)
    if not _BRACKET_BODY.fullmatch(body):
        return None
    parts = [part.strip().lower() for part in body.split(",")]
    if not parts or not all(part in _NON_SCOPE_TAGS for part in parts):
        return None
    return "" if match.group(1) else f"[{', '.join(parts)}]"


def render_tag_list() -> str:
    lines = ["【話し方のタグ：言葉の前に置く】"]
    for group in _GROUP_ORDER:
        entries = [item for item in ACTING_ITEMS if item["kind"] == "delivery" and item["group"] == group and item["prompt"]]
        lines.append(group + ": " + " / ".join(f"[{item['tag']}] {item['ja']}" for item in entries))
    events = [item for item in ACTING_ITEMS if item["kind"] == "event" and item["prompt"]]
    lines.append("【音のタグ：音を入れたい位置に置く】")
    lines.append(" / ".join(f"[{item['tag']}] {item['ja']}" for item in events))
    scopes = [item for item in ACTING_ITEMS if item["kind"] == "scope" and item["prompt"]]
    lines.append("【囲むタグ：囲んで必ず閉じる】")
    lines.append(" / ".join(f"<{item['tag']}>…</{item['tag']}> {item['ja']}" for item in scopes))
    return "\n".join(lines)


def items_for_client() -> list[dict]:
    return [
        {key: item[key] for key in ("tag", "ja", "kind", "emoji")}
        for item in ACTING_ITEMS if item["tag"] is not None
    ]


def _is_removable_emoji_codepoint(char: str) -> bool:
    code = ord(char)
    return (
        0x1F000 <= code <= 0x1FAFF
        or 0x2300 <= code <= 0x23FF
        or char in _REMOVABLE_EMOJI_MARKERS
    )


def _known_emoji_end(text: str, index: int) -> tuple[int, dict] | None:
    for item in _KNOWN_EMOJI_ITEMS:
        normalized = item["emoji"].replace("\ufe0f", "")
        cursor = index
        matched = True
        for char in normalized:
            if cursor >= len(text) or text[cursor] != char:
                matched = False
                break
            cursor += 1
            if cursor < len(text) and text[cursor] == "\ufe0f":
                cursor += 1
        if matched:
            return cursor, item
    return None


def _emoji_end(text: str, index: int) -> tuple[int, dict | None] | None:
    known = _known_emoji_end(text, index)
    if known:
        return known
    if not _is_removable_emoji_codepoint(text[index]):
        return None
    cursor = index + 1
    while cursor < len(text) and _is_removable_emoji_codepoint(text[cursor]):
        cursor += 1
    return cursor, None


def _next_sentence_boundary(text: str, start: int, terminators: str) -> tuple[int, int]:
    termset = set(terminators)
    index = start
    while index < len(text) and text[index] not in termset:
        index += 1
    if index == len(text):
        return len(text), len(text)
    body_end = index + 1
    while body_end < len(text) and text[body_end] in termset:
        body_end += 1
    segment_end = body_end
    while segment_end < len(text):
        emoji_start = segment_end
        while emoji_start < len(text) and text[emoji_start].isspace():
            emoji_start += 1
        emoji = _emoji_end(text, emoji_start) if emoji_start < len(text) else None
        if emoji is None:
            break
        segment_end = emoji[0]
    return body_end, segment_end


def _transform_emoji_region(
    text: str,
    delivery: list[str],
    starts: list[str],
    scopes: list[str],
) -> str:
    out: list[str] = []
    index = 0
    while index < len(text):
        emoji = _emoji_end(text, index)
        if emoji is None:
            out.append(text[index])
            index += 1
            continue
        end, item = emoji
        if item is not None and item["tag"] is not None:
            if item["kind"] == "delivery":
                if item["tag"] not in delivery:
                    delivery.append(item["tag"])
            elif item["kind"] == "event":
                tag = f"[{item['tag']}]"
                if item.get("place", "here") == "start":
                    starts.append(tag)
                else:
                    out.append(tag)
            elif item["kind"] == "scope":
                scopes.append(item["tag"])
        index = end
    return "".join(out)


def convert_emoji(text: str, terminators: str) -> str:
    """Replace supported acting emojis and remove unsupported emoji codepoints."""
    if not any(_is_removable_emoji_codepoint(char) for char in text):
        return text
    output: list[str] = []
    start = 0
    while start < len(text):
        body_end, segment_end = _next_sentence_boundary(text, start, terminators)
        segment = text[start:segment_end]
        body_length = body_end - start
        leading_length = len(segment) - len(segment.lstrip())
        leading = segment[:leading_length]
        body = segment[leading_length:body_length]
        tail = segment[body_length:]
        delivery: list[str] = []
        starts: list[str] = []
        scopes: list[str] = []
        body = _transform_emoji_region(body, delivery, starts, scopes)
        tail = _transform_emoji_region(tail, delivery, starts, scopes)
        opening = "".join(f"<{tag}>" for tag in scopes)
        closing = "".join(f"</{tag}>" for tag in reversed(scopes))
        delivery_tag = f"[{', '.join(delivery[:2])}]" if delivery else ""
        output.append(leading + opening + "".join(starts) + delivery_tag + body + closing + tail)
        start = segment_end
    return "".join(output)


def sanitize_tags(text: str) -> str:
    """Keep only well-formed English bracket tags and the seven scoped tags."""
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "[":
            close = text.find("]", index + 1)
            next_open = text.find("[", index + 1)
            if close >= 0 and (next_open < 0 or close < next_open):
                candidate = text[index + 1:close]
                if _BRACKET_BODY.fullmatch(candidate):
                    normalized = ", ".join(part.strip().lower() for part in candidate.split(","))
                    out.append(f"[{normalized}]")
                index = close + 1
                continue
            cursor = index + 1
            while cursor < len(text) and text[cursor] in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ,'-":
                cursor += 1
            index = cursor if cursor > index + 1 else index + 1
            continue
        if char == "]":
            index += 1
            continue
        if char == "<":
            match = _ANY_ANGLE_MARKUP.match(text, index)
            if match:
                converted = _angle_known_tag(match)
                if converted is not None:
                    out.append(converted)
                    index = match.end()
                    continue
            if match and len(match.group(0)) <= 30:
                name = match.group(2).lower()
                if name in SCOPED_TAGS:
                    out.append(f"</{name}>" if match.group(1) else f"<{name}>")
                index = match.end()
                continue
        out.append(char)
        index += 1
    return "".join(out)


def strip_directions(text: str, *, known_only: bool = False) -> str:
    """Remove acting directions while leaving emoji and ordinary text untouched."""
    text = _SCOPE_MARKUP.sub("", text)
    # < > で書かれた表の話し方・音のタグ（<soft breathy giggle> など）も取り除く
    text = _ANY_ANGLE_MARKUP.sub(lambda m: "" if _angle_known_tag(m) is not None else m.group(0), text)

    def remove_bracket(match: re.Match) -> str:
        if not known_only:
            return ""
        parts = [part.strip() for part in match.group(1).split(",")]
        return "" if parts and all(part in _KNOWN_TAGS for part in parts) else match.group(0)

    return re.sub(r"\[([a-z][a-z ,'-]{0,59})\]", remove_bracket, text)


def is_tag_only_or_partial(text: str) -> bool:
    """Return whether the text contains only whitespace and complete/trailing tags."""
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        if text[index] == "[":
            close = text.find("]", index + 1)
            next_open = text.find("[", index + 1)
            if close >= 0 and (next_open < 0 or close < next_open):
                index = close + 1
                continue
            if close < 0 and next_open < 0:
                return True
            return False
        if text[index] == "<":
            close = text.find(">", index + 1)
            next_open = text.find("<", index + 1)
            if close >= 0 and (next_open < 0 or close < next_open):
                index = close + 1
                continue
            if close < 0 and next_open < 0:
                return True
            return False
        return False
    return True


class ActingSession:
    """Carry delivery and scope tags across ordered TTS chunks in one reply."""

    def __init__(self, profile: str, terminators: str, *, whisper: bool = False):
        self.profile = profile
        self.terminators = terminators
        # ASMRモード: v5 でかたまり全体を <whisper>…</whisper> で囲む
        self.whisper = whisper
        self._delivery: str | None = None
        self._open_scopes: list[str] = []

    @staticmethod
    def _is_event_tag(content: str) -> bool:
        parts = [part.strip() for part in content.split(",")]
        if any(part in _EVENT_TAGS for part in parts):
            return True
        return any(word in _EVENT_WORDS for word in re.findall(r"[a-z]+", content.lower()))

    def _balance_scopes(self, text: str) -> str:
        text = "".join(f"<{tag}>" for tag in self._open_scopes) + text
        stack: list[str] = []
        out: list[str] = []
        index = 0
        for match in _SCOPE_MARKUP.finditer(text):
            out.append(text[index:match.start()])
            is_close, name = match.group(1), match.group(2).lower()
            if not is_close:
                out.append(f"<{name}>")
                stack.append(name)
            elif stack and stack[-1] == name:
                out.append(f"</{name}>")
                stack.pop()
            index = match.end()
        out.append(text[index:])
        for name in reversed(stack):
            out.append(f"</{name}>")
        self._open_scopes = stack
        balanced = "".join(out)
        while True:
            previous = balanced
            for name in SCOPED_TAGS:
                balanced = re.sub(r"<" + re.escape(name) + r">\s*</" + re.escape(name) + r">", "", balanced)
            if balanced == previous:
                return balanced

    def _leading_tags_end(self, text: str) -> tuple[int, bool]:
        index = 0
        has_delivery = False
        while index < len(text):
            scope = re.match(r"<(" + _SCOPE_PATTERN + r")>", text[index:], re.IGNORECASE)
            if scope:
                index += scope.end()
                continue
            if text[index] == "[":
                close = text.find("]", index + 1)
                if close >= 0 and _BRACKET_BODY.fullmatch(text[index + 1:close]):
                    content = text[index + 1:close].lower()
                    if not self._is_event_tag(content):
                        has_delivery = True
                    index = close + 1
                    continue
            break
        return index, has_delivery

    def prepare(self, text: str) -> str:
        if self.profile != "v5":
            return strip_directions(text, known_only=True)

        text = sanitize_tags(convert_emoji(text, self.terminators)).strip()
        if self.whisper:
            # 全体を囁きで囲むので、LLM が書いた囁き・勢いよくの囲むタグは外す
            text = _WHISPER_CONFLICT.sub("", text).strip()
        text = self._balance_scopes(text)

        last_delivery = None
        for match in re.finditer(r"\[([a-z][a-z ,'-]{0,59})\]", text):
            content = match.group(1)
            if not self._is_event_tag(content):
                last_delivery = content
        leading_end, leading_has_delivery = self._leading_tags_end(text)
        if self._delivery and not leading_has_delivery:
            carried = f"[{self._delivery}]"
            text = text[:leading_end] + carried + text[leading_end:]
        if last_delivery is not None:
            self._delivery = last_delivery

        if not strip_directions(text).strip():
            return ""
        if self.whisper:
            return f"<whisper>{text}</whisper>"
        return text
