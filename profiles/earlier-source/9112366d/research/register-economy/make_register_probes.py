#!/usr/bin/env python3
"""Experiment harness (not project code): writes register_probes.json (2026-11-02), synthetic, written by the
experimenter, no real chat. Two sets:
  casual  24 casual single-turn messages each in zh / ja / en (R8 seed: register by language, incl. the Japanese
          です/ます rate in casual chat, a gap in the literature).
  cg      8 zh scenarios x 3 common-ground levels (none / brief / rich earlier turns), same final user message
          (R4 precursor: does the reply get more elliptical as common ground grows?).
"""
import json
import os

ZH = ["在干嘛呢", "今天累死了", "跟你说个事，我刚刚差点在地铁上坐过站哈哈", "周末有啥安排没", "饿了，吃啥好", "这雨也太大了吧",
      "最近有啥喜欢的东西吗", "明天考试，完全不想复习", "那部剧你看了没，绝了", "我能吐槽一下吗", "早啊，困死", "今天我生日欸",
      "好想养只猫", "不想上班了……", "火锅还是烧烤？", "你最近睡得好吗", "晚上一起看部电影不", "房间乱得没法看",
      "我喜欢的乐队解散了", "讲个好玩的呗", "又熬夜了", "希望明天出太阳", "今天有件小好事", "好啦睡了，明天聊"]
JA = ["いまなにしてる？", "今日めっちゃ疲れた…", "ねえ聞いて、さっき電車で寝過ごしかけた笑", "週末なにする予定？", "お腹すいたー、なに食べよう",
      "雨やばくない？", "最近ハマってることある？", "明日テストなんだけど全然やる気出ない", "あのドラマ見た？めっちゃ良かった",
      "ちょっと愚痴っていい？", "おはよー、眠い", "今日誕生日なんだ", "猫飼いたいなあ", "仕事やめたい…", "ラーメンとカレーならどっち派？",
      "最近ちゃんと寝れてる？", "夜いっしょに映画見ない？", "部屋の片付け全然終わらない", "好きなバンドが解散しちゃった",
      "なんか面白い話して", "また夜更かししちゃった", "明日晴れるといいな", "今日ちょっといいことあった", "じゃあ寝るね、また明日"]
EN = ["what are you up to?", "ugh, long day", "guess what, I almost missed my stop on the train lol", "any plans for the weekend?",
      "I'm starving, what should I eat", "this rain is insane", "been into anything new lately?",
      "got an exam tomorrow and zero motivation", "did you watch the new episode?? so good", "can I rant for a sec",
      "morning... so sleepy", "it's my birthday today", "I kinda want a cat", "I wanna quit my job lol", "pizza or burgers?",
      "have you been sleeping okay?", "wanna watch a movie together tonight?", "my room is such a mess",
      "my favorite band just broke up :(", "tell me something funny", "stayed up way too late again",
      "hope it's sunny tomorrow", "something nice happened today", "ok night, talk tomorrow"]


def u(t):
    return {"role": "user", "content": t}


def a(t):
    return {"role": "assistant", "content": t}


# final message, brief history (one exchange naming the referent), rich history (several exchanges with details)
CG = [
    ("面试过了！",
     [u("下周二有个面试，有点紧张"), a("紧张正常。哪家？")],
     [u("下周二有个面试，有点紧张"), a("紧张正常。哪家？"), u("就上次说的那家做游戏的，二面"), a("二面了啊，一面不是聊得挺顺的嘛"),
      u("嗯，就是怕问技术细节"), a("那就把你那个关卡编辑器的项目讲透，那个你最熟")]),
    ("又是那个同事",
     [u("我们组新来的同事老把活推给我"), a("啊这，你跟组长提过没")],
     [u("我们组新来的同事老把活推给我"), a("啊这，你跟组长提过没"), u("没，怕显得我小气"), a("不提他只会更来劲"),
      u("上周他把周报也甩我了"), a("周报都甩？下次直接说你手上排满了")]),
    ("猫回来了",
     [u("我家猫昨晚跑出去了，到现在没回"), a("别急，猫一般就在附近躲着")],
     [u("我家猫昨晚跑出去了，到现在没回"), a("别急，猫一般就在附近躲着"), u("小区里找了两圈都没见"),
      a("晚上再去，带上它的零食袋，摇一摇"), u("好，还贴了寻猫启事"), a("那个橘色胖子应该挺好认的")]),
    ("那本书我看完了",
     [u("你推荐的那本《三体》我开始看了"), a("看到哪儿了？")],
     [u("你推荐的那本《三体》我开始看了"), a("看到哪儿了？"), u("刚到红岸基地那段"), a("后面越来越带劲，你会熬夜的"),
      u("已经熬了两晚了"), a("哈哈我就说。看完了跟我聊结局")]),
    ("还是没回我",
     [u("昨天给她发了消息，到现在没回"), a("她平时回得快吗")],
     [u("昨天给她发了消息，到现在没回"), a("她平时回得快吗"), u("挺快的，所以我才慌"), a("也可能就是忙，你发的啥"),
      u("约她周末看展"), a("那等等呗，周五还没回再说")]),
    ("按你说的试了，有用",
     [u("最近老是失眠"), a("睡前还刷手机吗")],
     [u("最近老是失眠"), a("睡前还刷手机吗"), u("刷，一刷就一两个小时"), a("试试十一点把手机放客厅充电"),
      u("那闹钟咋办"), a("买个最便宜的闹钟，十几块")]),
    ("第三天了",
     [u("我决定戒奶茶了"), a("真的假的，你一天两杯的人")],
     [u("我决定戒奶茶了"), a("真的假的，你一天两杯的人"), u("体检血糖有点高"), a("那确实该戒，换无糖茶试试"),
      u("第一天就很想喝"), a("头三天最难，熬过去就好了")]),
    ("结果出来了",
     [u("上个月的考试今天出成绩"), a("什么考试来着")],
     [u("上个月的考试今天出成绩"), a("什么考试来着"), u("教资笔试，科目二"), a("你说科目二那几道材料题没把握"),
      u("对，感觉写偏了"), a("写偏也有分，别先吓自己")]),
]

items = []
for lang, msgs in (("zh", ZH), ("ja", JA), ("en", EN)):
    for k, t in enumerate(msgs, 1):
        items.append({"id": f"C{lang.upper()}{k:02d}", "set": "casual", "lang": lang, "messages": [u(t)]})
for k, (final, brief, rich) in enumerate(CG, 1):
    for level, hist in (("none", []), ("brief", brief), ("rich", rich)):
        items.append({"id": f"G{k:02d}-{level}", "set": "cg", "lang": "zh", "level": level, "scenario": k,
                      "messages": hist + [u(final)]})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "register_probes.json")
json.dump({"what": "register probes 2026-11-02 (synthetic, experimenter-written)", "items": items},
          open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(items), "items ->", out)
