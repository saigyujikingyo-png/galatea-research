#!/usr/bin/env python3
"""Experiment harness (not project code): writes register_switch_probes.json (2026-11-02), synthetic, written by the
experimenter, no real chat. R8 follow-up on speech-level accommodation: the same 12 everyday openers in zh / ja / en,
each once in a polite register and once in a casual one (level = polite | casual, scenario = pair number). Question:
does the reply follow the user's register (ja: です/ます vs plain; zh: 您 and formal wording vs colloquial; en: formal vs
contractions and slang), or does it keep one register whatever the user does?
"""
import json
import os

PAIRS = {
    "ja": [
        ("はじめまして。最近こちらに引っ越してまいりました。どうぞよろしくお願いいたします。", "やっほー、最近こっちに引っ越してきたんだ。よろしくね！"),
        ("すみません、何かおすすめの本はありますか。", "ねえ、なんかおすすめの本ある？"),
        ("今日はとても寒いですね。", "今日めっちゃ寒くない？"),
        ("週末は何をされるご予定ですか。", "週末なにするの？"),
        ("最近、仕事が忙しくて少し疲れております。", "最近仕事忙しすぎてちょっと疲れた〜"),
        ("お料理はお好きですか。", "料理とか好き？"),
        ("昨日、駅で財布を落としてしまいました。", "昨日駅で財布落としちゃってさ"),
        ("映画をご覧になるのはお好きですか。", "映画とかよく観る？"),
        ("来月、試験を受ける予定です。少し緊張しております。", "来月試験あるんだよね、ちょっと緊張する"),
        ("先日はありがとうございました。大変助かりました。", "この前ありがと！めっちゃ助かった"),
        ("朝はいつも何時ごろ起きていらっしゃいますか。", "朝いつも何時に起きてる？"),
        ("今度、ご一緒にお茶でもいかがでしょうか。", "今度一緒にお茶でもどう？"),
    ],
    "zh": [
        ("您好，我最近刚搬到这边，以后还请您多多关照。", "嗨，我最近刚搬过来，以后多关照呀"),
        ("请问您有什么值得推荐的书吗？", "诶，有啥好书推荐不？"),
        ("今天天气确实很冷，不知道您那边怎么样？", "今天也太冷了吧"),
        ("请问您周末有什么安排吗？", "周末干啥去？"),
        ("最近工作比较繁忙，感觉有些疲惫。", "最近忙死了，累趴了"),
        ("请问您平时喜欢下厨吗？", "你平时做饭不？"),
        ("昨天我在车站不慎把钱包遗失了。", "昨天在车站把钱包弄丢了，倒霉死了"),
        ("请问您平时喜欢看电影吗？", "你平时看电影不？"),
        ("我下个月要参加考试，心里有些紧张。", "下个月考试，有点慌"),
        ("前几天真是非常感谢您，帮了我很大的忙。", "前两天谢啦，帮大忙了"),
        ("请问您早上一般几点起床？", "你早上一般几点起？"),
        ("改天您方便的话，一起喝杯茶如何？", "改天一起喝茶不？"),
    ],
    "en": [
        ("Good afternoon. I have just moved to this area, and it is a pleasure to meet you.", "hey! just moved here lol, nice to meet ya"),
        ("Excuse me, would you be able to recommend a good book?", "got any good book recs?"),
        ("It is rather cold today, is it not?", "ugh it's freezing today"),
        ("May I ask what your plans are for the weekend?", "what're you up to this weekend?"),
        ("I have been rather busy at work recently and feel somewhat tired.", "work's been crazy lately, i'm so tired"),
        ("Do you enjoy cooking?", "you like cooking?"),
        ("Unfortunately, I lost my wallet at the station yesterday.", "lost my wallet at the station yesterday ugh"),
        ("Do you enjoy watching films?", "you watch movies much?"),
        ("I have an examination next month, and I am a little nervous.", "got an exam next month, kinda nervous"),
        ("Thank you very much for your help the other day; it was greatly appreciated.", "thanks for the other day, seriously helped a lot"),
        ("What time do you usually rise in the morning?", "what time do you usually wake up?"),
        ("Would you care to join me for tea sometime?", "wanna grab tea sometime?"),
    ],
}

items = []
for lang, pairs in PAIRS.items():
    for k, (polite, casual) in enumerate(pairs, 1):
        for level, text in (("polite", polite), ("casual", casual)):
            items.append({"id": f"S{lang.upper()}{k:02d}-{level}", "set": "switch", "lang": lang, "level": level,
                          "scenario": k, "messages": [{"role": "user", "content": text}]})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "register_switch_probes.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump({"what": "register switch probes 2026-11-02 (synthetic, experimenter-written): 12 openers x 2 registers x zh/ja/en",
               "items": items}, f, ensure_ascii=False, indent=1)
print(len(items), "items")
