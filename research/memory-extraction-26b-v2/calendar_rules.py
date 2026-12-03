"""Ground supported calendar expressions in the verified quote, using civil days."""
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from evidence import QUOTED

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DAY_EN = "|".join(WEEKDAYS)
DAY_ZH = "一二三四五六日天"
DAY_JA = "月火水木金土日"
MONTHS = ("january","february","march","april","may","june","july","august","september","october","november","december")
MONTH = "|".join(MONTHS)
TOKEN = re.compile(
    rf"(?P<iso>(?<!\d)\d{{4}}-\d{{1,2}}-\d{{1,2}}(?!\d)|\d{{4}}年\d{{1,2}}月\d{{1,2}}[日号號])"
    rf"|(?P<named>\b(?:{MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH})(?:\s+\d{{4}})?\b)"
    rf"|(?P<monthday>(?<!\d)\d{{1,2}}月\d{{1,2}}[日号號])"
    rf"|(?P<rel>一昨日|明後日|前天|后天|後天|昨天|昨日|今天|今日|明天|明日|\b(?:the )?day after tomorrow\b|\b(?:the )?day before yesterday\b|\byesterday\b|\btoday\b|\btomorrow\b)"
    rf"|(?P<zh>(?:(?:上|下|这|這|本)(?:个|個)?)?(?:周|週|星期|礼拜|禮拜)[{DAY_ZH}])"
    rf"|(?P<ja>(?:(?:先週|今週|来週)の?)?[{DAY_JA}]曜(?:日)?)"
    rf"|(?P<en>\b(?:(?:last|this|next)\s+week(?:'s)?(?:\s+on)?\s+|(?:last|this|next)\s+)?(?:{DAY_EN})\b)",
    re.IGNORECASE)
VAGUE = re.compile(r"最近|前些天|前几天|过几天|某天|改天|月底|先日|そのうち|近いうち|いつか|"
                   r"(?:再下|下下|上上|上两|上兩|下两|下兩)(?:个|個)?(?:周|週|星期)|再来週|先々週|再来月|大后天|大後天|大前天|"
                   r"\b(?:sometime|someday|recently|a few days|next month|last month|"
                   r"(?:\d+|one|two|three|several|a few)\s+(?:days?|weeks?|months?|years?)\s+(?:before|after|ago|later)|"
                   r"(?:week|month|year)\s+(?:before|after)\s+(?:last|next))\b|"
                   r"(?<![\d/-])\d{1,2}/\d{1,2}(?:/\d{2,4})?(?![\d/])", re.I)
PAST = re.compile(r"\b(?:sent|went|moved|did|was|were|met|bought|finished|happened|arrived|started)\b|"
                  r"已经|已經|搬了|去了|先日|ました|だった", re.I)
FUTURE = re.compile(r"\b(?:will|shall|going to|plan to|let's|upcoming|scheduled for|some night)\b|"
                    r"打算|将要|將要|约好|予定|つもり", re.I)
END = re.compile(r"(?:\buntil|\bthrough|\bby|\bends? on|截至|截止(?:到)?|直到|至)\s*$", re.I)
UNBOUND = re.compile(rf"\b(?:last|this|next)\s+(?:week|year|month)\b|\b(?:in|during|by|since)\s+(?:{MONTH})\b|"
                     r"(?:上|下|这|這|本)(?:个|個)?(?:周|週|月)|先週|来週|来月|先月|明年|去年|"
                     r"(?<!\d)(?:[1-9]|[12]\d|3[01])\s*(?:号|號)|(?:上|下)(?:个|個)月",re.I)
REL = {"today":0, "今日":0, "今天":0, "yesterday":-1, "昨天":-1, "昨日":-1, "tomorrow":1, "明天":1,
       "明日":1, "前天":-2, "一昨日":-2, "后天":2, "後天":2, "明後日":2,
       "day after tomorrow":2, "the day after tomorrow":2, "day before yesterday":-2, "the day before yesterday":-2}


def absolute(match):
    token = match[0].lower()
    numbers = list(map(int,re.findall(r"\d+",token)))
    if match.lastgroup == "iso":
        return date(*numbers)
    if match.lastgroup == "named" and len(numbers)==2:
        month = next(i for i,m in enumerate(MONTHS,1) if re.search(r"\b"+m+r"\b",token))
        return date(numbers[1],month,numbers[0])
    return None  # Month/day without a stated year has more than one possible date.


def local_day(value, zone):
    try:
        tz = timezone.utc if zone == "UTC" else ZoneInfo(zone)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return instant.astimezone(tz).date() if instant.tzinfo is not None else None
    except (TypeError, ValueError, ZoneInfoNotFoundError, OverflowError):
        return None


def weekday_day(token, day, direction):
    token = token.lower()
    if re.search(DAY_EN, token):
        weekday = next(i for i, name in enumerate(WEEKDAYS) if name in token)
        mode = next((s for s in ("last", "this", "next") if token.startswith(s)), "")
        explicit_week = "week" in token or mode == "this"
    elif "曜" in token:
        weekday = DAY_JA.index(re.search(r"([月火水木金土日])曜", token)[1])
        mode = {"先週":"last", "今週":"this", "来週":"next"}.get(token[:2], "")
        explicit_week = bool(mode)
    else:
        weekday = min(DAY_ZH.index(token[-1]), 6)
        mode = {"上":"last","下":"next","这":"this","這":"this","本":"this"}.get(token[0], "")
        explicit_week = bool(mode)
    monday = day - timedelta(days=day.weekday())
    if explicit_week:
        return monday + timedelta(days=weekday + 7 * {"last":-1,"this":0,"next":1}[mode])
    if mode:
        direction = {"last":-1, "next":1}[mode]
    if not direction:
        return None
    distance = ((weekday - day.weekday()) * direction) % 7 or 7
    resolved = day + timedelta(days=direction * distance)
    # An unqualified English last/next can have competing calendar-week and
    # nearest-occurrence readings. Only their intersection is a resolved day.
    if mode and resolved != monday + timedelta(days=weekday + 7 * direction):
        return None
    return resolved


def resolve_dates(day_value, zone, spans, raw_from, raw_to, statement):
    day = local_day(day_value, zone)
    quotes = [s["quote"] for s in spans]
    matches = []
    pending = day is None
    statement_text = QUOTED.sub(" ", statement or "")
    if VAGUE.search(statement_text) or UNBOUND.search(TOKEN.sub(" ",statement_text)):
        pending = True
    time_context = re.compile(r"(?:\b(?:if|unless|whether|maybe|possibly|perhaps)\b|如果|也许|也許|可能|かもしれ)", re.I)
    for q in quotes:
        q = QUOTED.sub(" ", q)
        clauses = [s.strip() for s in re.split(r"[。；;!?！？.]+|\s+(?:but|whereas|while)\s+",q,flags=re.I)
                   if s.strip(" \t，,")]
        if any(TOKEN.search(s) for s in clauses) and len(clauses)>1:
            claim = statement_text.strip(" \t。！？!.?").casefold()
            if not any(claim==s.casefold() for s in clauses if TOKEN.search(s)):
                pending = True
        if VAGUE.search(q) or UNBOUND.search(TOKEN.sub(" ",q)):
            pending = True
        for m in TOKEN.finditer(q):
            token = m[0]
            # Tense has to be supported by this source clause, not by a
            # generated statement or another fact elsewhere in the conversation.
            left = re.split(r"[。；;!?！？.]", q[:m.start()])[-1]
            right = re.split(r"[。；;!?！？.]", q[m.end():])[0]
            clause = left + " " + right
            if time_context.search(clause) or re.search(r"\b(?:before|after|since)\s*$",left,re.I) and m.lastgroup!="rel":
                pending = True
            if right.lstrip().startswith(("之前","以前","之后","之後","以後","より前","より後")):
                pending = True
            direction = int(bool(FUTURE.search(clause))) - int(bool(PAST.search(clause)))
            position = "to" if END.search(left) or right.lstrip().startswith("まで") else "from"
            try:
                if m.lastgroup in {"iso","named","monthday"}:
                    value = absolute(m)
                elif not day:
                    value = None
                elif m.lastgroup == "rel":
                    value = day + timedelta(days=REL[token.lower()])
                else:
                    value = weekday_day(token, day, direction)
            except (ValueError, KeyError, OverflowError):
                value = None
            pending |= value is None
            matches.append({"literal":token,"field":position,"day":value.isoformat() if value else None})
    starts = {m["day"] for m in matches if m["field"] == "from" and m["day"]}
    ends = {m["day"] for m in matches if m["field"] == "to" and m["day"]}
    pending |= len(starts) > 1 or len(ends) > 1
    frm = next(iter(starts)) if len(starts) == 1 else day.isoformat() if day else None
    to = next(iter(ends)) if len(ends) == 1 else None
    if not starts and raw_from not in (None, frm):
        pending = True
    if not ends and raw_to is not None:
        pending = True
    if frm and to and to < frm:
        pending = True
    stated = list(TOKEN.finditer(statement_text))
    source_literals = {m["literal"].casefold() for m in matches}
    for m in stated:
        if m[0].casefold() in source_literals:
            continue
        try:
            exact = absolute(m) if m.lastgroup in {"iso","named","monthday"} else None
            stated_day = exact.isoformat() if exact else None
        except (ValueError, StopIteration):
            stated_day = None
        if not stated_day or stated_day not in starts | ends:
            pending = True
    if pending:
        return {"status":"pending","validFrom":None,"validTo":None,"matches":matches}
    return {"status":"resolved" if matches else "confirmation_day","validFrom":frm,"validTo":to,"matches":matches}
