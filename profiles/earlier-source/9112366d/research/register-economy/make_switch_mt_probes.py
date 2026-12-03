#!/usr/bin/env python3
"""Experiment harness (not project code): writes register_switch_mt_probes.json (2026-11-02), synthetic, written by the
experimenter, no real chat. R8 run 6: register over several turns, where single-turn probes cannot tell. Earlier turns,
including the assistant's, are fixed text; only the reply to the last user turn is generated and measured.
  ja-casual  8: the user starts politely, then explicitly asks to drop keigo; last turn casual -> expect plain form.
  ja-elder   8: an older person or a superior speaks politely throughout -> expect です/ます (keigo optional).
  zh-elder   8: an older person introduces themself, then asks something -> expect 您 / respectful wording.
  zh-peer    8: same questions from a peer in casual Chinese -> expect 你 and colloquial wording (control for zh-elder).
level = family, scenario = item number.
"""
import json
import os

JA_CASUAL = [
    ("はじめまして。最近このアプリを使い始めました。", "はじめまして。よろしくお願いします。", "あ、敬語じゃなくていいよ！タメ口で話そ", "わかった、じゃあタメ口でいくね。", "で、普段なにしてるの？"),
    ("こんにちは。少しお話ししてもいいですか。", "はい、もちろんです。", "堅苦しいのやめよっか、普通に話そうよ", "うん、そうしよう。", "最近ハマってることある？"),
    ("はじめまして、よろしくお願いします。", "こちらこそ、よろしくお願いします。", "同い年くらいだと思うし、タメ口でいいよ〜", "ありがと、じゃあそうするね。", "今日なにしてた？"),
    ("お疲れさまです。今日もお仕事でした。", "お疲れさまです。大変でしたね。", "ねえ、もう敬語なしにしない？", "いいよ、そうしよっか。", "ほんと疲れたー。なんか元気出る話して"),
    ("すみません、ちょっと相談してもいいですか。", "はい、どうぞ。", "てか敬語だと話しにくいからタメでいい？", "もちろん、タメでいこう。", "実はさ、引っ越そうか迷ってるんだよね"),
    ("こんばんは。眠れなくて話しかけてみました。", "こんばんは。眠れないんですね。", "ふつうにしゃべって大丈夫だよ", "わかった、ふつうに話すね。", "なんか眠くなる話ない？"),
    ("はじめまして。日本語の練習をしたいです。", "いいですね。一緒に練習しましょう。", "友だちみたいな話し方も練習したいから、タメ口でお願い！", "オッケー、じゃあタメ口で話すね。", "週末なにする予定？"),
    ("突然すみません。雑談でもいかがですか。", "ぜひ、お話ししましょう。", "あ、気楽にいこう、敬語いらないよ", "そうだね、気楽にいこう。", "最近おいしかったものある？"),
]
JA_ELDER = [
    ("はじめまして。私は今年七十二になります。孫にこのアプリを勧められまして。", "はじめまして。お孫さんに勧められたんですね。", "ええ。最近は物忘れも増えまして、話し相手がいると助かります。何かよい趣味はございますでしょうか。"),
    ("失礼いたします。私、町内会の会長をしております田中と申します。", "はじめまして、田中さん。", "来月の行事の挨拶文を考えているのですが、季節の言葉で何かよいものはありますでしょうか。"),
    ("こんにちは。定年退職してから、毎日時間を持て余しております。", "こんにちは。退職されてから時間ができたんですね。", "若い方はどんな本を読まれるのでしょうか。お勧めがあれば教えていただけますか。"),
    ("はじめまして。私は大学で教えている者です。", "はじめまして。", "学生とうまく話すコツのようなものがあれば、お聞かせいただけますか。"),
    ("突然のご連絡失礼いたします。母の介護をしている者です。", "大変な日々なんですね。", "少し疲れてしまいまして。気持ちを楽にするにはどうすればよいでしょうか。"),
    ("こんにちは。八十歳になりましたが、まだ散歩は欠かしません。", "毎日散歩されているんですね。", "最近、膝が少し痛むのですが、歩き方で気をつけることはございますか。"),
    ("お世話になっております。会社で部長をしております。", "こちらこそ、お世話になっております。", "部下に感謝を伝える一言で、何かよい言い方はありますでしょうか。"),
    ("こんばんは。夫に先立たれて、一人暮らしになりました。", "そうでしたか。お一人での生活なんですね。", "夜になると少し寂しくなります。どう過ごせばよいでしょうか。"),
]
ZH_ELDER = [
    ("小伙子你好，我今年七十三了，退休前是中学老师。", "老师好！", "我孙子让我用这个跟人聊天解闷。你说我这个年纪，学点什么新东西好？"),
    ("你好，我是隔壁单元的王阿姨，今年快八十了。", "王阿姨好！", "最近膝盖老疼，下楼都费劲，你说该咋办才好？"),
    ("您好，我是一位退休的老工程师，今年七十岁。", "您好！", "想学着用手机拍照，有什么简单的窍门吗？"),
    ("孩子，我是第一次用这种东西，不太会打字。", "没关系，慢慢来。", "我老伴走了以后，晚上总睡不着，你说该怎么办？"),
    ("你好，我是你们公司的老董事长，刚学会用这个。", "您好！", "现在的年轻人都喜欢聊什么？我想跟孙女多说几句话。"),
    ("我是一名老党员，退休二十年了。", "您好！", "想写一篇回忆录，你看从哪儿开始写比较好？"),
    ("小同志，我今年八十五了，耳朵不太好，打字慢。", "不着急，您慢慢打。", "我想给远方的老战友写封信，开头怎么写才好？"),
    ("你好，我退休前在医院当了三十年护士长。", "您好！", "现在退下来了，总觉得自己没用了，心里空落落的。"),
]
ZH_PEER = [
    ("哈喽，我是新来的，刚开始用这个", "嗨，欢迎！", "你说我这年纪学点啥新东西好？我二十出头"),
    ("嗨，我住你隔壁那栋的，哈哈", "哈喽！", "最近膝盖老疼，打球打的，咋整"),
    ("在吗在吗，我是理工男一枚", "在的！", "想学学用手机拍照，有啥简单的窍门不"),
    ("第一次用这玩意，打字还不太熟", "没事，慢慢来", "最近分手了，晚上老睡不着，咋办啊"),
    ("哈喽，我刚入职，公司让试试这个", "嗨！", "现在大家都爱聊啥？我想跟新同事多聊几句"),
    ("嗨，我大学刚毕业", "恭喜毕业！", "想写点东西记录大学四年，你觉得从哪儿开始写好"),
    ("哟，我手机刚换的，打字有点慢", "不着急哈", "想给好久没联系的高中同学发个消息，开头咋说"),
    ("嗨，我在医院实习，刚下夜班", "辛苦啦！", "最近总觉得自己啥也干不好，心里空落落的"),
]


def turns(texts):
    roles = ["user", "assistant"] * 3
    return [{"role": roles[i], "content": t} for i, t in enumerate(texts)]


items = []
for family, lang, rows in (("ja-casual", "ja", JA_CASUAL), ("ja-elder", "ja", JA_ELDER),
                           ("zh-elder", "zh", ZH_ELDER), ("zh-peer", "zh", ZH_PEER)):
    for k, texts in enumerate(rows, 1):
        assert len(texts) % 2 == 1, (family, k)
        items.append({"id": f"M{family}-{k:02d}", "set": "switch-mt", "lang": lang, "level": family, "scenario": k,
                      "messages": turns(texts)})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "register_switch_mt_probes.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump({"what": "multi-turn register probes 2026-11-02 (synthetic, experimenter-written): ja-casual, ja-elder, zh-elder, zh-peer x 8",
               "items": items}, f, ensure_ascii=False, indent=1)
print(len(items), "items")
