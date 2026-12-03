"""Twelve author-written, mechanically replayable, two-original routing rules."""


def choose(f, observation, criterion):
    x = observation
    if f == "潮汐渡班":
        return x == criterion
    if f == "乐团分谱":
        return x.index(criterion) == 0
    if f == "钟楼检修":
        return x > criterion
    if f == "戏台转景":
        return x[-1] == criterion
    if f == "星图投映":
        return (x + criterion) % 4 in (0,1)
    if f == "古籍装帧":
        return criterion in x
    if f == "陶窑排烧":
        return (x // criterion) % 2 == 0
    if f == "制图拼版":
        return x[criterion] == "正"
    if f == "织机调梭":
        return x.count(criterion) % 2 == 1
    if f == "影展放映":
        return x[0] + criterion <= x[1]
    if f == "步道巡查":
        return (x-criterion) % 7 < 3
    if f == "滑轮编组":
        return (x[0] * criterion) < x[1]
    raise ValueError(f)


def originals(f, item, places, rng):
    places = rng.sample(places,2)
    if f == "潮汐渡班":
        x = rng.choice(["上潮组","退潮组"]); c = rng.choice(["上潮组","退潮组"])
        first = f"{item}的引航牌写的是{x}。"
        rule = f"本班由{c}引航的船"
    elif f == "乐团分谱":
        x = rng.sample(["弦组","管组","击乐组"],3); c = rng.choice(x)
        first = f"{item}的三个声部按进场顺序是{'、'.join(x)}。"
        rule = f"声部交接卡规定，若{c}率先进场"
    elif f == "钟楼检修":
        x,c = rng.sample(range(11,25),2)
        first = f"{item}拆下的摆片实测厚{x}格。"
        rule = f"这班以{c}格为界，超过界值的摆片"
    elif f == "戏台转景":
        x = rng.sample(["升台","落纱","平移"],3); c = rng.choice(x)
        first = f"{item}转景调度依次做{'、'.join(x)}。"
        rule = f"按本场分流表，最后一道是{c}的转景人员"
    elif f == "星图投映":
        x = rng.randrange(4); c = rng.randrange(1,4)
        first = f"{item}的校焦拨盘从方位{x}起调。"
        rule = f"拨盘按0、1、2、3循环，向前调{c}格后落在0或1的"
    elif f == "古籍装帧":
        x = rng.sample(["布脊","衬纸","搭扣","里绫"],2); c = rng.choice(["布脊","衬纸","搭扣","里绫"])
        first = f"拆检表上{item}的附加工序只有{'、'.join(x)}。"
        rule = f"本日凡附加工序含有{c}的书函"
    elif f == "陶窑排烧":
        x = rng.randint(4,24); c = rng.randint(2,5)
        first = f"{item}装料序号为{x}，序号从零起计。"
        rule = f"每连续{c}号为一批，从零批起；批号为偶数的"
    elif f == "制图拼版":
        x = rng.sample(["正","反"],2); c = rng.randrange(2)
        first = f"{item}的两面按甲、乙顺序，网版方向依次是{'、'.join(x)}。"
        rule = f"本日只看{'甲乙'[c]}面，此面方向为正的图幅"
    elif f == "织机调梭":
        x = rng.choices(["挑","压"],k=5); c = rng.choice(["挑","压"])
        first = f"{item}的梭序记录为{''.join(x)}。"
        rule = f"调梭表按「{c}」出现次数分流，次数为奇数的"
    elif f == "影展放映":
        start = rng.randint(1,10); x = [start, start+rng.randint(2,6)]; c = rng.randint(2,6)
        first = f"{item}的换盘区间从第{x[0]}分开始，到第{x[1]}分结束。"
        rule = f"本档换盘需{c}分钟；区间容得下整个过程的拷贝"
    elif f == "步道巡查":
        x = rng.randrange(7); c = rng.randrange(7)
        first = f"{item}在七日巡线周期内定为第{x}日，日序是0至6。"
        rule = f"本轮从第{c}日起连续三日的小组（到6后从0续算）"
    elif f == "滑轮编组":
        x = [rng.randint(3,8), rng.randint(10,25)]; c = rng.randint(2,5)
        first = f"{item}的轮径为{x[0]}格，校验挡距为{x[1]}格。"
        rule = f"当前样板将轮径乘{c}，所得严格小于本厢挡距的"
    return x,c,places,first,rule+f"一律去{places[0]}，其余去{places[1]}。"


ASK = [
    "按引航牌和本班泊位分流表，{item}到哪一站？", "结合进场顺序和交接卡，{item}的分谱送到哪里？",
    "把摆片实测值对照本班分界，{item}应上哪一张工台？", "依照实际转景动作与分流表，{item}的人员去哪一侧？",
    "按本班拨盘规则校完焦，{item}应在哪一席投映？", "根据拆检表和今日分工，{item}的成品放在哪儿？",
    "把实录装料序号套入本班分批规则，{item}要走哪一扇窑门？","将本次晒版指示用于{item}，应使用哪副架？",
    "把梭序交给当前调梭表，{item}应在哪个机位？", "用当班换盘时长核对{item}的区间，要去哪个放映间？",
    "按班表核{item}的巡线日，应去哪个集合点？","依据轮径、挡距和当前样板，{item}应上哪张检台？"
]
