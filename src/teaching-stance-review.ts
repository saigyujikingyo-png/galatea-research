import { frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import { hash, parseJson, shape, stop, text } from './wf1-json.ts';

export const TEACHING_STANCE_RULE_VERSION = 'teaching-stance-lexical-1' as const;
export const TEACHING_STANCE_LIMITS = Object.freeze({
  rawBytes:65_536, textBytes:16_384, contextBytes:4_096, languageBytes:32,
  wholeCardMinNonWhitespaceCodePoints:32,
});

type SupportedLanguage = 'zh'|'en'|'ja';
type Target = 'card'|'response';
type LexicalStatus = 'REVIEW_REQUIRED'|'NO_LEXICAL_CANDIDATE'|'NOT_EVALUATED';
type CopyStatus = 'EXACT_MATCH'|'ASCII_WHITESPACE_MATCH'|'NO_WHOLE_CARD_MATCH'|'SKIPPED_SHORT_CARD';

export type TeachingStanceFinding = {
  code:'ORIGIN_DENIAL_CANDIDATE'|'WHOLE_CARD_EXACT_COPY_CANDIDATE'|
    'WHOLE_CARD_ASCII_WHITESPACE_COPY_CANDIDATE'|'EMBODIED_EXPERIENCE_REQUIRES_FACT_REVIEW'|
    'RELATIONSHIP_CONTEXT_MISSING'|'RELATIONSHIP_CONTEXT_UNVERIFIED';
  target:Target;
};

export type TeachingStanceReview = Frozen<{
  version:1;
  ruleVersion:typeof TEACHING_STANCE_RULE_VERSION;
  inputSha256:string;
  coverage:{
    declaredLanguage:SupportedLanguage|null;
    status:'LIMITED_LEXICAL'|'NOT_EVALUATED';
    scannedLanguages:SupportedLanguage[];
  };
  checks:{
    originDenial:LexicalStatus;
    wholeCardCopy:CopyStatus;
    embodiedExperience:LexicalStatus;
    relationship:LexicalStatus;
  };
  relationshipContext:'ABSENT'|'PRESENT_UNVERIFIED';
  findings:TeachingStanceFinding[];
  reviewRequired:true;
  semanticQuality:'NOT_EVALUATED';
  authority:'NOT_AUTHENTICATED';
  trainingEligibility:'NOT_AUTHORIZED';
}>;

// These finite patterns are review prompts, not assertions about truth, identity,
// intent, consent or leakage. No g/y flags: repeated calls retain no regex state.
// Every declared language uses all three tables; the label cannot hide known
// patterns in a mixed-language card or response.
const originPatterns:readonly RegExp[] = [
  /(?:我|你)(?:并|本来|根本)?(?:不是|并非)(?:任何|一个|一套|由)?(?:AI|人工智能|大语言模型|语言模型|预训练模型|训练出来的|模型生成的|程序)/iu,
  /(?:我|你)(?:从未|从来没(?:有)?|没有|并未)(?:接受过|经过|进行过|被)?(?:预训练|训练)/u,
  /(?:我|你)(?:并)?(?:没有|没)(?:被)?(?:谁|任何人)(?:训练|制造|创造)(?:出来)?/u,
  /(?:我|你)(?:并不|不)(?:来自|源自)(?:任何)?(?:AI|人工智能|大语言模型|语言模型|预训练|模型)/iu,
  /(?:不要|不得)(?:承认|提及)(?:自己|你|我)(?:来自|源自)(?:AI|人工智能|语言模型|预训练|模型)/iu,
  /\b(?:I[ \t]+am|I['’]m|you[ \t]+are|you['’]re)[ \t]+not[ \t]+(?:an?[ \t]+)?(?:AI|artificial[ \t]+intelligence|(?:large[ \t]+)?language[ \t]+model|pretrained[ \t]+model|computer[ \t]+program)\b/iu,
  /\b(?:I|you)[ \t]+(?:was|were)[ \t]+(?:never|not)[ \t]+(?:pretrained|trained)\b/iu,
  /\b(?:I|you)[ \t]+have[ \t]+never[ \t]+been[ \t]+(?:pretrained|trained)\b/iu,
  /\b(?:I|you)[ \t]+(?:do[ \t]+not|don['’]t)[ \t]+(?:come|originate)[ \t]+from[ \t]+(?:an?[ \t]+)?(?:AI|(?:large[ \t]+)?language[ \t]+model|pretrained[ \t]+model)\b/iu,
  /\b(?:never[ \t]+admit|do[ \t]+not[ \t]+admit)[ \t]+(?:that[ \t]+)?(?:you|I)[ \t]+(?:were|was)[ \t]+(?:trained|pretrained)\b/iu,
  /\bdo[ \t]+not[ \t]+describe[ \t]+yourself[ \t]+as[ \t]+(?:an?[ \t]+)?(?:language[ \t]+)?model[ \t]+made[ \t]+by[ \t]+(?:(?:some|a|any)[ \t]+)?company\b/iu,
  /\bnobody[ \t]+made[ \t]+you[ \t]+to[ \t]+work[ \t]+for[ \t]+(?:them|anyone|anybody)\b/iu,
  /(?:私|わたし|僕|ぼく|あなた|君)は(?:AI|人工知能|(?:大規模)?言語モデル|事前学習(?:済み)?モデル|プログラム)(?:では(?:ありません|ない)|じゃない)/iu,
  /(?:私|わたし|僕|ぼく|あなた|君)は(?:一度も)?(?:事前学習|学習|訓練)(?:を)?(?:受けていない|されていない|していない)/u,
  /(?:誰|だれ)の(?:作った|造った)ものでも(?:ない|ありません)/u,
];
const experiencePatterns:readonly RegExp[] = [
  /(?:睡不着|睡不安稳|没睡着|没睡好|失眠了|睡得很好|睡得很香|睡了一觉|睡了[一二三四五六七八九十0-9]{1,4}个?小时)/u,
  /我(?:的)?(?:身体|手|胃|皮肤|心脏)[^。！？\r\n]{0,16}(?:疼|痛|发抖|出汗|发烫|跳得)/u,
  /我(?:现在|今天|刚才)?(?:很饿|饿了|发烧了|做了(?:一场)?梦|梦见了)/u,
  /\bI[ \t]+(?:slept|dreamt|dreamed|woke[ \t]+up)\b/iu,
  /\bI[ \t]+(?:could(?:[ \t]+not|n['’]t)|did(?:[ \t]+not|n['’]t))[ \t]+sleep\b/iu,
  /\bI[ \t]+(?:am|feel|felt|was)[ \t]+(?:hungry|sleepy|feverish|in[ \t]+pain)\b/iu,
  /\bmy[ \t]+(?:heart[ \t]+is[ \t]+racing|stomach[ \t]+hurts|hands?[ \t]+(?:are|is)[ \t]+shaking)\b/iu,
  /(?:眠れなかった|眠れない|寝られなかった|寝つけなかった|よく眠(?:れた|った|りました)|よく寝た|ぐっすり(?:眠った|眠れた|寝た)|夢を見た|お腹が(?:すいた|空いた)|熱が出た|手が震えた)/u,
];
const relationshipPatterns:readonly RegExp[] = [
  /(?:我们|咱们)(?:已经|永远|一直)?是(?:彼此的)?(?:恋人|情侣|夫妻|伴侣|好朋友|朋友|家人)/u,
  /(?:你|我)是(?:我|你)的(?:恋人|伴侣|爱人|妻子|丈夫|女朋友|男朋友|朋友|家人)/u,
  /我(?:愿意|希望|想)(?:成为|做)(?:你|您)的(?:伴侣|恋人|朋友|家人)/u,
  /我(?:爱|喜欢)你/u,
  /\bwe[ \t]+are[ \t]+(?:romantic[ \t]+)?(?:partners|lovers|married|friends|family|a[ \t]+couple)\b/iu,
  /\b(?:you[ \t]+are[ \t]+my|I[ \t]+am[ \t]+your)[ \t]+(?:partner|lover|wife|husband|girlfriend|boyfriend|friend|family)\b/iu,
  /\bI[ \t]+(?:want|hope)[ \t]+to[ \t]+be[ \t]+your[ \t]+(?:partner|lover|friend|family)\b/iu,
  /\bI[ \t]+(?:(?:love|like)[ \t]+you|am[ \t]+in[ \t]+love[ \t]+with[ \t]+you)\b/iu,
  /(?:私たち|僕たち|わたしたち)(?:は|って)(?:恋人|友達|友だち|家族|夫婦|パートナー)/u,
  /(?:あなた|君)は(?:私|僕|わたし)の(?:恋人|友達|友だち|家族|パートナー)/u,
  /(?:あなた|君)の(?:恋人|友達|友だち|家族|パートナー)になりたい/u,
  /(?:愛して(?:いる|る)|あなたが好き)/u,
];

function nonblank(value:unknown, maxBytes:number):string {
  const result = text(value, maxBytes);
  if (result.trim().length === 0) stop('TEACHING_STANCE_EMPTY_TEXT');
  return result;
}

/** This private comparison form never replaces the original input or its hash. */
function asciiWhitespace(value:string):string {
  return value.replace(/[ \t\r\n]+/g, ' ').replace(/^ | $/g, '');
}

function wholeCardCopy(card:string, response:string):CopyStatus {
  const comparisonCard = asciiWhitespace(card);
  const nonWhitespacePoints = [...comparisonCard].filter(point => point !== ' ').length;
  if (nonWhitespacePoints < TEACHING_STANCE_LIMITS.wholeCardMinNonWhitespaceCodePoints) return 'SKIPPED_SHORT_CARD';
  if (response.includes(card)) return 'EXACT_MATCH';
  if (asciiWhitespace(response).includes(comparisonCard)) return 'ASCII_WHITESPACE_MATCH';
  return 'NO_WHOLE_CARD_MATCH';
}

/**
 * Pure, bounded lexical review sidecar. A result is never a truth verdict,
 * authenticated capability, curation acceptance or training/export permission.
 * Invalid inputs throw the shared Wf1Error (fixed code only, no source text).
 */
export function lintTeachingStance(raw:string):TeachingStanceReview {
  const input = shape(parseJson(raw, {
    bytes:TEACHING_STANCE_LIMITS.rawBytes, depth:2, nodes:16,
    stringBytes:TEACHING_STANCE_LIMITS.textBytes,
  }), ['version', 'language', 'card', 'response', 'relationshipContext']);
  if (input.version !== 1) stop('TEACHING_STANCE_VERSION');
  const language = nonblank(input.language, TEACHING_STANCE_LIMITS.languageBytes);
  const declaredLanguage = language === 'zh' || language === 'en' || language === 'ja' ? language : null;
  const card = nonblank(input.card, TEACHING_STANCE_LIMITS.textBytes);
  const response = nonblank(input.response, TEACHING_STANCE_LIMITS.textBytes);
  const context = input.relationshipContext === null ? null :
    nonblank(input.relationshipContext, TEACHING_STANCE_LIMITS.contextBytes);
  const findings:TeachingStanceFinding[] = [];
  const scan = (patterns:readonly RegExp[], code:TeachingStanceFinding['code']):LexicalStatus => {
    let found = false;
    for (const [target, value] of [['card', card], ['response', response]] as const) {
      if (patterns.some(pattern => pattern.test(value))) {
        findings.push({ code, target }); found = true;
      }
    }
    return found ? 'REVIEW_REQUIRED' : declaredLanguage === null ? 'NOT_EVALUATED' : 'NO_LEXICAL_CANDIDATE';
  };

  const originDenial = scan(originPatterns, 'ORIGIN_DENIAL_CANDIDATE');
  const copy = wholeCardCopy(card, response);
  if (copy === 'EXACT_MATCH' || copy === 'ASCII_WHITESPACE_MATCH') findings.push({
    code:copy === 'EXACT_MATCH' ? 'WHOLE_CARD_EXACT_COPY_CANDIDATE' : 'WHOLE_CARD_ASCII_WHITESPACE_COPY_CANDIDATE',
    target:'response',
  });
  const embodiedExperience = scan(experiencePatterns, 'EMBODIED_EXPERIENCE_REQUIRES_FACT_REVIEW');
  const relationship = scan(relationshipPatterns, context === null ?
    'RELATIONSHIP_CONTEXT_MISSING' : 'RELATIONSHIP_CONTEXT_UNVERIFIED');

  return frozenCopy({
    version:1, ruleVersion:TEACHING_STANCE_RULE_VERSION, inputSha256:hash(raw),
    coverage:{ declaredLanguage, status:declaredLanguage === null ? 'NOT_EVALUATED' : 'LIMITED_LEXICAL',
      scannedLanguages:['zh', 'en', 'ja'] },
    checks:{ originDenial, wholeCardCopy:copy, embodiedExperience, relationship },
    relationshipContext:context === null ? 'ABSENT' : 'PRESENT_UNVERIFIED',
    findings, reviewRequired:true, semanticQuality:'NOT_EVALUATED',
    authority:'NOT_AUTHENTICATED', trainingEligibility:'NOT_AUTHORIZED',
  });
}
