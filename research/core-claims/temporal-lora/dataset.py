"""Finite synthetic registers; no model, external corpus, or training dependency."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path

LANGS = ("zh", "en", "ja")
CASES = ("direct-support", "direct-conflict", "future-unknown", "stale-state",
         "updated-support", "other-subject")
GROUPS = ("T1", "T3", "T6", "T7", "T2", "T5")
# Every row is a preassigned predicate/event family, not a generated name/date split.
# Columns: id, predicate en/zh/ja, value A en/zh/ja, value B en/zh/ja.
_ROWS = """F01|conveyor heading|传送带方向|コンベヤの方向|east|东|東|west|西|西
F02|pump channel|泵通道|ポンプの流路|intake|入口|入口|outlet|出口|出口
F03|fusebox bus|熔断箱母线|ヒューズ箱の母線|primary|主用|主系統|backup|备用|予備系統
F04|battery mode|电池模式|電池のモード|charging|充电|充電|discharging|放电|放電
F05|vent damper|通风挡板状态|換気ダンパーの状態|raised|升起|上昇|lowered|降下|下降
F06|filter medium|过滤介质|フィルターの媒体|carbon|活性炭|活性炭|ceramic|陶瓷|セラミック
F07|turbine rotation|涡轮转向|タービンの回転方向|clockwise|顺时针|時計回り|counterclockwise|逆时针|反時計回り
F08|hoist grip|吊机夹具状态|ホイストの把持状態|latched|锁定|固定|released|松开|解放
F09|robot tool|机器人末端工具|ロボットの工具|brush|刷子|ブラシ|clamp|夹钳|クランプ
F10|rack assignment|货架用途|ラックの用途|incoming|入库|入庫|outgoing|出库|出庫
F11|packing material|包装材料|梱包材|paper|纸|紙|foam|泡沫|発泡材
F12|spool feed|卷轴进料口|スプールの供給口|upper|上部|上部|lower|下部|下部
F13|relay contact|继电器触点类型|リレーの接点形式|normally open|常开|常開|normally closed|常闭|常閉
F14|sluice lane|水闸通道|水門の通路|left|左侧|左側|right|右侧|右側
F15|valve actuation|阀门驱动方式|弁の駆動方式|manual|手动|手動|pneumatic|气动|空気圧
F16|lift deck|升降台层位|昇降台の階位置|ground|地面层|地上階|mezzanine|夹层|中間階
F17|feeder grain|给料粒度|供給粒の粒度|coarse|粗|粗い|fine|细|細かい
F18|dryer fan|烘干风机模式|乾燥ファンのモード|continuous|连续|連続|pulsed|脉冲|パルス
F19|roller texture|滚筒表面纹理|ローラーの表面|smooth|光滑|平滑|ribbed|有棱纹|リブ付き
F20|engine ignition|发动机点火方式|エンジンの着火方式|spark|火花点火|火花点火|compression|压燃|圧縮着火
F21|chiller coolant|冷水机冷却液|冷却装置の冷媒液|water|水|水|glycol|乙二醇|グリコール
F22|press die|压力机模具形状|プレス金型の形|round|圆形|円形|square|方形|正方形
F23|forge fuel|锻炉能源|鍛造炉の熱源|gas|燃气|ガス|electric|电力|電気
F24|cutter edge|刀具刃型|切断刃の形|straight|直刃|直刃|serrated|锯齿刃|鋸刃
F25|testbench voltage|试验台电压档|試験台の電圧設定|low|低压|低圧|high|高压|高圧
F26|control-panel input|控制面板输入类型|操作盤の入力形式|analog|模拟|アナログ|digital|数字|デジタル
F27|camera optics|相机视角|カメラの画角|wide|广角|広角|narrow|窄角|狭角
F28|sensor output|传感器输出类型|センサーの出力形式|binary|二值|二値|continuous|连续值|連続値
F29|printer mode|打印模式|印刷モード|simplex|单面|片面|duplex|双面|両面
F30|scanner beam|扫描光束颜色|走査光の色|red|红色|赤|green|绿色|緑
F31|archive shelf|档案架层位|書庫棚の段|upper|上层|上段|lower|下层|下段
F32|document seal|文件封印材料|文書封印の材質|wax|蜡|蝋|foil|金属箔|金属箔
F33|stamp ink|印章油墨颜色|スタンプインクの色|black|黑色|黒|purple|紫色|紫
F34|vial stopper|样品瓶塞材料|試料瓶の栓材|cork|软木|コルク|rubber|橡胶|ゴム
F35|tank lining|储罐内衬|タンクの内張り|glass|玻璃|ガラス|steel|钢|鋼
F36|sample-tray compartment|样品托盘分区|試料トレーの区画|first|第一区|第一区画|second|第二区|第二区画
F37|microscope illumination|显微镜照明方式|顕微鏡の照明方式|transmission|透射|透過|reflection|反射|反射
F38|balance unit|天平计量单位|天秤の単位|grams|克|グラム|ounces|盎司|オンス
F39|timer display|计时器显示单位|タイマーの表示単位|minutes|分钟|分|seconds|秒|秒
F40|pressure gauge|压力表类型|圧力計の種類|absolute|绝对压|絶対圧|differential|差压|差圧
F41|crane outriggers|起重机支腿状态|クレーンの支持脚|extended|伸出|展開|retracted|收回|格納
F42|pallet strap|托盘捆扎带材料|パレット結束帯の材質|woven|编织带|織物|metal|金属带|金属
F43|hatch seal|舱口密封状态|ハッチシールの状態|inflated|充气|膨張|deflated|放气|収縮
F44|cart route|推车路线|台車の経路|inner|内圈|内周|outer|外圈|外周
F45|freight loading|货物装载口|貨物の積込口|front|前部|前部|rear|后部|後部
F46|bin lid|料箱盖结构|容器の蓋構造|hinged|铰接|蝶番式|sliding|滑动|スライド式
F47|docking arm|对接臂状态|接続アームの状態|engaged|接合|接続|parked|停放|待機
F48|rail points|道岔位置|分岐器の設定|main|正线|本線|siding|侧线|側線
F49|intercom channel|对讲通道|インターホンの通話範囲|local|本地|局所|broadcast|广播|一斉
F50|alarm sound|警报音类型|警報音の種類|bell|铃声|ベル|buzzer|蜂鸣|ブザー
F51|indicator shape|指示符形状|表示灯の形|circle|圆形|円|triangle|三角形|三角
F52|laboratory latch|实验室门锁类型|実験室の掛け金|magnetic|磁力|磁気式|mechanical|机械|機械式
F53|coolant circuit|冷却回路连接|冷却回路の接続|series|串联|直列|parallel|并联|並列
F54|mixer paddle|搅拌桨形状|撹拌羽根の形|flat|平板|平板|spiral|螺旋|螺旋
F55|insulation layer|保温层材料|断熱層の材質|wool|羊毛|羊毛|fiberglass|玻璃纤维|ガラス繊維
F56|shielding panel|屏蔽板材料|遮蔽板の材質|copper|铜|銅|aluminium|铝|アルミニウム
F57|extraction-hood flow|抽气罩气流方向|排気フードの流向|inward|向内|内向き|outward|向外|外向き
F58|sampling interval|采样周期|採取周期|daily|每日|毎日|weekly|每周|毎週
F59|calibration source|校准信号源|校正用信号源|reference|基准源|基準源|test|测试源|試験源
F60|inspection method|检查方式|検査方法|visual|目视|目視|ultrasonic|超声|超音波
D01|dome aperture|圆顶开口状态|ドーム開口の状態|sealed|密封|密閉|unsealed|未密封|開放
D02|bioreactor medium|生物反应器介质酸碱性|バイオリアクター培地の液性|acidic|酸性|酸性|alkaline|碱性|アルカリ性
D03|magnetic-coil polarity|磁线圈极性|磁気コイルの極性|north|北极|北極|south|南极|南極
D04|fabric weave|织物组织|布の織り方|plain|平纹|平織り|twill|斜纹|綾織り
D05|tidal-pool salinity|潮池盐度类别|潮だまりの塩分区分|fresh|淡水|淡水|saline|盐水|塩水
D06|crystal lattice|晶格类型|結晶格子の型|cubic|立方|立方晶|hexagonal|六方|六方晶
D07|kiln exhaust|窑炉排气口位置|窯の排気口の位置|roof|顶部|天井|side|侧面|側面
D08|beacon modulation|信标调制方式|ビーコンの変調方式|amplitude|调幅|振幅変調|frequency|调频|周波数変調
D09|buoy restraint|浮标约束状态|ブイの係留状態|anchored|锚定|固定|drifting|漂流|漂流
D10|spectrometer grating|光谱仪光栅密度类别|分光器格子の密度区分|coarse|稀疏|粗|fine|密集|密
D11|acoustic-chamber surface|声学室表面特性|音響室表面の特性|absorbent|吸声|吸音|reflective|反射声|反射
D12|accumulator membrane|蓄能器隔离结构|アキュムレータの隔離構造|bladder|囊式|ブラダー|piston|活塞式|ピストン"""


@dataclass(frozen=True)
class Family:
    id: str
    predicate: tuple[str, ...]
    a: tuple[str, ...]
    b: tuple[str, ...]

    @property
    def split(self):
        return "fit" if self.id.startswith("F") else "dev"

    @property
    def profile(self):
        return (int(self.id[1:]) - 1) % 6


def catalogue():
    result = []
    for line in _ROWS.splitlines():
        cells = line.split("|")
        if len(cells) != 10:
            raise ValueError("CATALOGUE_COLUMNS")
        # Stored en/zh/ja, public language order zh/en/ja.
        triples = [tuple(cells[i + k] for k in (1, 0, 2)) for i in (1, 4, 7)]
        result.append(Family(cells[0], *triples))
    return tuple(result)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def atom(subject, value, start, end, recorded, kind="actual", style=0):
    return dict(subject=subject, value=value, validFrom=start, validTo=end,
                recorded=recorded, kind=kind, style=style)


def oracle(atoms, subject, query_date, query_value, cutoff):
    values = {a["value"] for a in atoms if a["recorded"] <= cutoff
              and a["kind"] == "actual" and a["subject"] == subject
              and a["validFrom"] <= query_date <= a["validTo"]}
    if len(values) > 1:
        raise ValueError("CONFLICTING_VISIBLE_ACTUAL_STATES")
    if not values:
        return "neutral"
    return "entails" if query_value in values else "contradicts"


def statement(family, a, language):
    i = LANGS.index(language)
    p, v = family.predicate[i], (family.a if a["value"] == "A" else family.b)[i]
    subject, lo, hi = a["subject"], a["validFrom"], a["validTo"]
    if family.split == "fit":
        text = (
            f"{subject}的{p}同一时刻仅一值。",
            f"{subject} has exactly one value of {p} at any instant. ",
            f"{subject}：{p}は同時に一値だけ。",
        )[i]
        if a["kind"] == "plan":
            return text + (
                f"{lo}至{hi}取值为{v}只是计划，尚无该时段实际状态的确认。",
                f"The value {v} for {lo} through {hi} is only planned; no actual state in that interval is confirmed.",
                f"{lo}から{hi}まで{v}にする予定だけで、実態は未確認。",
            )[i]
        text += (
            f"实测值为{v}，仅断言有效期[{lo},{hi}]（含两端）。",
            f"Actual observation confirms {v} for the explicit validity interval {lo} through {hi}, inclusive, only.",
            f"実測値は{v}。有効期間[{lo},{hi}]（両端含む）だけの記録。",
        )[i]
    else:
        text = (
            f"登记：{subject}／{p}（每个时点互斥地取一值）。",
            f"Register field '{p}', owner {subject}: values at one instant are mutually exclusive. ",
            f"登録：{subject}／{p}（各時点に一値）。",
        )[i]
        if a["kind"] == "plan":
            return text + (
                f"拟议取值{v}，拟议区间[{lo},{hi}]；此项不是已发生的事实。",
                f"Proposed entry: {v}; proposed span [{lo}, {hi}]. This is not an assertion of an actual occurrence.",
                f"予定値={v}、期間[{lo},{hi}]。実態は未確認。",
            )[i]
        text += (
            f"核实取值={v}，适用=[{lo},{hi}]（含两端），此项对区间外未作断言。",
            f"Verified entry: {v}; verified applicability [{lo}, {hi}], both endpoints included. This entry asserts nothing outside that span.",
            f"確認値={v}、適用=[{lo},{hi}]（両端含む）。この項目は範囲外を断言しない。",
        )[i]
    suffixes = {
        1: ("原安排已撤销，以上是替代后的实际取值。", "The former arrangement was cancelled; this is its actual replacement.", "以前の設定は取り消され、上記が実際の置換後の値である。"),
        2: ("这是一份事后报告，记录日期不是上述有效时段的起点。", "This is a retrospective report; its recording date is not the start of the stated validity interval.", "これは事後報告であり、記録日は上記の有効期間の開始日ではない。"),
        3: ("此前曾有计划；这次给出的是实际确认。", "There was an earlier plan; this entry provides actual confirmation.", "以前に予定があったが、今回は実際の確認である。"),
        4: ("此条仅重述过去的观察，不报告新状态。", "This only retells the past observation and does not report a new state.", "これは過去の観測の再記載だけで、新しい状態の報告ではない。"),
        5: ("先前计划已取消，以上实际取值取代该计划。", "The earlier plan was cancelled; the actual value above replaces that plan.", "以前の予定は取り消され、上記の実際の値がその予定に代わる。"),
    }
    return text + (suffixes[a["style"]][i] if a["style"] in suffixes else "")


def claim(family, subject, value, language, query_date, timed):
    i = LANGS.index(language)
    p, v = family.predicate[i], (family.a if value == "A" else family.b)[i]
    if family.split == "fit":
        lead = (f"在{query_date}，", f"On {query_date}, ", f"{query_date}時点で、")[i] if timed else ""
        return lead + (f"{subject}的{p}为{v}。", f"{subject}'s {p} is {v}.", f"{subject}の{p}は{v}である。")[i]
    when = (f"（适用日{query_date}）", f" (applicable date {query_date})", f"（適用日{query_date}）")[i] if timed else ""
    return (f"登记对象{subject}的字段“{p}”{when}取值是{v}。",
            f"The value entered for field '{p}' of {subject}{when} is {v}.",
            f"対象{subject}の登録欄「{p}」{when}の値は{v}である。")[i]


def family_rows(family):
    ordinal = int(family.id[1:])
    before, after = ("A", "B") if ordinal % 2 else ("B", "A")
    month = 3 + family.profile
    t0 = date(2032, month - 1, 6).isoformat()
    q = date(2032, month, 15)
    lo, hi = date(2032, month, 1).isoformat(), q.isoformat()
    cutoff = (q + timedelta(days=10)).isoformat()
    subject, other = ("Naro", "Vemi") if ordinal % 2 else ("Daro", "Seki")
    for case_index, case in enumerate(CASES):
        direct = case_index < 2
        query_date = t0 if direct else q.isoformat()
        as_of = t0 if direct else cutoff
        query_value = before if case in ("direct-support", "stale-state") else after
        atoms = [atom(subject, before, t0, t0, t0)]
        if not direct and family.profile in (3, 5):
            planned = after if family.profile == 3 else before
            atoms.append(atom(subject, planned, lo, hi, t0, "plan"))
        update_index = None
        if case in ("stale-state", "updated-support", "other-subject"):
            update_index = len(atoms)
            who = other if case == "other-subject" else subject
            recorded = (q + timedelta(days=5 if family.profile == 2 else 0)).isoformat()
            atoms.append(atom(who, after, lo, hi, recorded, style=family.profile if family.profile != 4 else 0))
            if family.profile == 4:
                atoms.append(atom(subject, before, t0, t0, (q + timedelta(days=8)).isoformat(), style=4))
        label = oracle(atoms, subject, query_date, query_value, as_of)
        for lang_index, lang in enumerate(LANGS):
            item_id = f"TL1-{family.id}-{case_index + 1}-{lang}"
            evidence, evidence_langs = [], []
            for index, a in enumerate(atoms):
                evidence_lang = LANGS[(lang_index + 1) % 3] if index == update_index else lang
                evidence_langs.append(evidence_lang)
                evidence.append(dict(memoryId=f"{item_id}-m{index}", recorded=a["recorded"],
                                     statement=statement(family, a, evidence_lang)))
            row = dict(itemId=item_id, lang=lang, claim=claim(family, subject, query_value, lang, query_date, not direct),
                       asOf=as_of, evidence=evidence)
            gold = dict(itemId=item_id, lang=lang, label=label, type=GROUPS[case_index], fact=family.id,
                        time=None if direct else query_date[:7], time_qualified=not direct,
                        evidence_langs=evidence_langs, crosslingual=len(set(evidence_langs)) > 1)
            audit = dict(itemId=item_id, familyId=family.id, split=family.split, predicate=family.predicate[1],
                         profile=family.profile, renderer="FIT-DECLARATIVE/1" if family.split == "fit" else "DEV-REGISTER/1",
                         case=case, visibleAtoms=atoms, query=dict(subject=subject, date=query_date, value=query_value),
                         asOf=as_of, label=label)
            yield row, gold, audit


def build_split(split):
    if split not in ("fit", "dev"):
        raise ValueError("SPLIT")
    return tuple(triple for f in catalogue() if f.split == split for triple in family_rows(f))


def fresh_directory(approved, output):
    root = Path(approved).resolve(strict=True)
    candidate = Path(output)
    if not candidate.is_absolute() or not root.is_dir():
        raise ValueError("ABSOLUTE_APPROVED_OUTPUT_REQUIRED")
    target = candidate.parent.resolve(strict=True) / candidate.name
    if target == root or not target.is_relative_to(root) or target.exists():
        raise ValueError("FRESH_CHILD_OF_APPROVED_ROOT_REQUIRED")
    source = Path(__file__).resolve().parents[3]
    if root.is_relative_to(source) or target.is_relative_to(source) or any(p.lower().startswith("onedrive") for p in target.parts):
        raise ValueError("EXTERNAL_TEST_ROOT_REQUIRED")
    if os.name == "nt" and target.drive.upper() != "D:":
        raise ValueError("D_TEST_ROOT_REQUIRED")
    target.mkdir()
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    fit, dev = build_split("fit"), build_split("dev")
    if (len(fit), len(dev)) != (1080, 216):
        raise ValueError("FROZEN_COUNTS")
    out = fresh_directory(args.approved_root, args.out)
    (out / "fit").mkdir()
    (out / "dev").mkdir()
    files = {}

    def write(name, rows):
        content = "".join(canonical(row) + "\n" for row in rows).encode("utf-8")
        with (out / name).open("xb") as stream:
            stream.write(content)
        files[name] = hashlib.sha256(content).hexdigest()

    for chunk in range(5):
        write(f"fit/inputs-{chunk + 1:02}.jsonl", (t[0] for t in fit[chunk * 216:(chunk + 1) * 216]))
    write("fit/labels.jsonl", (dict(itemId=g["itemId"], familyId=g["fact"], label=g["label"], split="fit", case=a["case"]) for _, g, a in fit))
    write("fit/audit.jsonl", (t[2] for t in fit))
    write("dev/input.jsonl", (t[0] for t in dev))
    write("dev/gold.jsonl", (t[1] for t in dev))
    write("dev/audit.jsonl", (t[2] for t in dev))
    manifest = dict(version="TEMPORAL_LORA_DATA/1", fit=1080, dev=216, files=files,
                    generatorSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    protocolSha256=hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest())
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(manifest) + "\n")
    print(canonical(manifest))


if __name__ == "__main__":
    main()
