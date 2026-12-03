"""Exact, speaker-bound evidence and conservative per-proposition language decisions."""
import re
from collections import defaultdict


def units(s):
    return len(s.encode("utf-16-le")) // 2


class SourceIndex:
    def __init__(self, dialogue):
        self.turns = dialogue["turns"]
        self.cache = {}

    def locate(self, span, *, historical=False):
        if not isinstance(span, dict):
            return {"status": "invalid_span"}
        original = span.get("turn")
        quote = span.get("quote")
        if type(original) is not int or not 0 <= original < len(self.turns):
            return {"status": "invalid_turn"}
        if not isinstance(quote, str) or not quote.strip() or "\0" in quote or re.search(r"[\ud800-\udfff]", quote):
            return {"status": "invalid_quote"}
        speaker = self.turns[original]["speaker"] if historical else span.get("speaker")
        if not isinstance(speaker, str) or speaker not in {t["speaker"] for t in self.turns}:
            return {"status": "unknown_speaker"}
        if quote not in self.cache:
            found = defaultdict(list)
            for n, turn in enumerate(self.turns):
                body = turn["text"]
                p = body.find(quote)
                while p >= 0:
                    start = units(body[:p])
                    found[turn["speaker"]].append((n, start, start + units(quote)))
                    p = body.find(quote, p + 1)
            self.cache[quote] = found
        found = self.cache[quote]
        hits = found.get(speaker, [])
        info = {"claimedTurn": original, "speaker": speaker, "speakerBasis": "old_claimed_turn" if historical else "explicit",
                "legalOccurrences": len(hits), "allOccurrences": sum(map(len, found.values()))}
        if len(hits) != 1:
            reason = "repeated" if hits else ("wrong_speaker" if found else "not_found")
            return {**info, "status": reason}
        n, start, end = hits[0]
        if self.turns[original]["speaker"] != speaker and quote in self.turns[original]["text"]:
            return {**info, "status": "speaker_turn_conflict"}
        # v1 has no independently declared speaker. Another speaker's identical
        # words make a post-hoc speaker rescue unidentifiable.
        if historical and info["allOccurrences"] != 1:
            return {**info, "status": "historical_speaker_ambiguous"}
        return {**info, "status": "exact" if n == original else "relocated",
                "turn": n, "start": start, "end": end, "quote": quote, "turnLang": self.turns[n].get("lang")}


QUOTED = re.compile(r"“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|《[^》]*》|\"[^\"]*\"|(?<!\w)'[^'\n]+'(?!\w)")
EN = set(("i my our we you she he they their her his it its your me us them him "
          "is are am was were be been being have has had will would shall should can could "
          "the a an from with to at in on by of as for since during after before between "
          "that because does did not do this these those which who where when how "
          "also already just never still each every some any last next").split())
EN_SUBJECT = re.compile(r"\b(?:i|we|you|he|she|they|it)(?:['’](?:m|ve|re|ll|d|s))?\b",re.I)
EN_PREDICATE = re.compile(r"\b(?:am|is|are|was|were|been|have|has|had|will|would|can|could|do|does|did|"
                          r"want|wants|like|likes|need|needs|live|lives|prefer|prefers|plan|plans|"
                          r"went|met|sent|told|got|came|made|took|said|bought|[a-z]{3,}(?:ed|ing))\b",re.I)
ZH = re.compile(r"我(?:们|們|的|想|要|不|打算|已经|昨天|喜欢|住)|他(?:们|們|的|是|在|从|不)|她(?:的|在|说|从|不)|"
                r"上周|下周|这周|本周|星期|喜欢|喜歡|已经|不再|搬到|想要|换成|我们|计划|忘掉|不要|告诉|记得|她说|我叫|的[一-鿿]")
JA = re.compile(r"(?:です|ます|ました|ません|だった|して|する|した|から|まで|です|ください|好き|"
                r"[ぁ-ゖ一-鿿ァ-ヺ](?:は|が|を|に|で|と|も|の)[ぁ-ゖ一-鿿ァ-ヺー]|[ぁ-ゖ]{3,})")
HAN = re.compile(r"[㐀-䶿一-鿿]")
ZH_CLAUSE = re.compile(r"[我你妳他她咱](?:们|們|现在|現在|从|從|刚|剛|就|还|還|没|沒|把|被|给|給|得|也|会|會|能|说|說|要|去|去过|在|穿|买|買|做|已经|住|不)|"
                       r"[一-鿿](?:了|着|过)[，。！？、\s]|(?:正在|不会|不會|不能|没有|沒有|因为|因為|所以|但是|而且|虽然|雖然|如果|以后|以前|每天|的时候|的時候|到时候|就会|就會|然后|然後|已经|還是|还是)|"
                       r"(?:把|给|給|对|對|讓|让|跟)[我你他她]|[我你他她](?:把|被)|[没沒]有|不[带帶想用做让讓]|(?:说|說|讲|講)了")
JA_GRAMMAR = re.compile(r"(?:です|ます|ました|ません|だった|する|した|して|ください|ている|てる|"
                        r"ので|けど|から|まで|という|つもり|[ぁ-ゖァ-ヾ一-鿿][はをが][ぁ-ゖ一-鿿ァ-ヾー])")


def linguistic_signal(text):
    """Quoted titles/names cannot vote for the enclosing assertion's language."""
    prose = QUOTED.sub(" ", text)
    # Remove title-case proper names with internal function words; in a
    # mixed-script sentence "The School of Art" does not establish English.
    prose = re.sub(r"\b(?:[A-Z][a-z]+\s+)(?:(?:of|the|and|for|at|in)\s+|[A-Z][a-z]+\s+)*[A-Z][a-z]+\b"," ",prose)
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", prose)
    expanded = re.sub(r"\b(i|you|we|they|he|she|it)['’](?:m|re|ve|ll|d|s)\b",r"\1 is",prose,flags=re.I)
    english = set(re.findall(r"[a-z]+",expanded.lower())) & EN
    cues = set()
    if len(words)>=3 and (len(english)>=2 or (EN_PREDICATE.search(expanded) and
              (english or EN_SUBJECT.search(expanded)))):
        cues.add("en")
    if JA_GRAMMAR.search(prose) or (JA.search(prose) and "en" not in cues):
        cues.add("ja")
    if ZH.search(prose) or ZH_CLAUSE.search(prose):
        cues.add("zh")
    return cues


def language_lock(statement, accepted_spans):
    cues = set()
    uncertain = False
    for span in accepted_spans:
        signals = linguistic_signal(span["quote"])
        label = span["turnLang"]
        if len(signals) != 1 or label not in (None, "mixed", *signals):
            uncertain = True
        cues.update(signals)
    observed = linguistic_signal(statement) if isinstance(statement, str) else set()
    source = next(iter(cues)) if len(cues) == 1 and not uncertain else None
    result = "pending" if not source or len(observed) != 1 else ("match" if source in observed else "translated")
    return {"status": result, "source": source, "evidenceSignals": sorted(cues), "statementSignals": sorted(observed)}


def speaker_conflict(statement, spans):
    """Detect an explicit reassignment of a directly quoted first-person claim."""
    if not isinstance(statement,str):
        return False
    first_person = {s["speaker"] for s in spans if re.match(r"\s*(?:I\b|my\b|we\b|our\b|我|私[はがの])",s["quote"],re.I)}
    attributed = re.search(r"\b(?:the\s+)?(partner|her)\s+(?:says|said|reports|reported|has|owns|plans)\b",
                           QUOTED.sub(" ",statement),re.I)
    return bool(first_person and attributed and first_person!={attributed[1].lower()})
