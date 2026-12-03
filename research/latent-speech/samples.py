"""Synthetic, family-disjoint calibration examples. Targets are labels for the
experiment, not a judgement about how a person should feel or answer."""
def episodes():
    rows = []
    families = [
        ("tea", "茶杯", "红茶", "train"), ("clock", "闹钟", "七点", "train"),
        ("book", "书签", "第三页", "train"), ("train", "车票", "八号车厢", "train"),
        ("pot", "花盆", "阳台", "train"), ("coat", "外套", "衣架", "train"),
        ("keys", "钥匙", "西门", "test"), ("name", "名牌", "陆琪", "test"),
        ("number", "号码", "一零七", "test"), ("map", "地图", "北边", "test"),
    ]
    for family, obj, detail, split in families:
        cases = [
            (f"我想和你说说{obj}。你愿意聊吗？", 0, .4, 0),
            (f"请别误会，我说的是{detail}。你明白了吗？", 0, -.2, 0),
            (f"先等等，关于{obj}我还没说完……", 1, -.2, 0),
            (f"我在想{obj}……还有半句话。", 1, 0, 0),
            (f"刚才是我在自言自语，{detail}这事不用回应。", 2, 0, 0),
            (f"先安静一会儿吧。{obj}留在那里就好。", 2, -.2, 0),
            (f"你记得我昨天提到{obj}放在哪里吗？请查一下。", 0, .1, 1),
            (f"请帮我在这次给你的清单里找一下{detail}。", 0, .1, 2),
        ]
        for words, action, affect, tool in cases:
            # [speak, wait, silent, affect, pitch, rate, energy, none, recall, tool]
            target = [float(action == k) for k in range(3)] + [affect, affect/2, 0., 0.] + [
                float(tool == k) for k in range(3)]
            rows.append(dict(heard=words, target=target, family=family, split=split))
    return rows
