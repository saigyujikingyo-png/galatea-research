"""Deterministic matched RGB-free test scenes for dense, fixed and motion-triggered inspection."""

from statistics import fmean

from paced_detail import inspection_due

WIDTH, HEIGHT = 64, 16
TICKS, RATE = 90, 30
FAMILIES = ("steady", "moving", "quiet-swap", "flicker", "entry-exit")
ARMS = ("dense", "fixed3", "fixed", "adaptive6", "paced6")


def render(family, variant, tick):
    # A 6x6 tile carries a detail bit in its left/right contrast. A coarse
    # sensor averages both halves of a cell-aligned tile.
    x = 8 + 8 * variant
    label, visible, background = 0, True, 24
    if family == "moving":
        x += min(36, max(0, tick - 15 - 3 * variant))
    elif family == "quiet-swap":
        label = int(tick >= 32 + 5 * variant)
    elif family == "flicker":
        background += 48 * ((tick // (5 + variant)) % 2)
        label = int(tick >= 64)
    elif family == "entry-exit":
        visible = 16 + variant <= tick < 68 - variant
        x += min(28, max(0, tick - 32))
    elif family != "steady":
        raise ValueError("unknown source")
    frame = bytearray([background]) * (WIDTH * HEIGHT)
    if visible:
        for y in range(5, 11):
            for dx in range(6):
                frame[y * WIDTH + x + dx] = 224 if (dx < 3) != bool(label) else 160
    return bytes(frame), (x, label) if visible else None


def periphery(frame):
    # Fixed low-bandwidth scan available to every policy. Eight contiguous cells on a
    # single scan line are independent of the downstream detailed recognizer.
    scan = frame[7 * WIDTH:8 * WIDTH]
    return tuple(sum(scan[i:i + 8]) / 8 for i in range(0, WIDTH, 8))


def recognize(frame):
    hits = [index for index, pixel in enumerate(frame) if pixel >= 128]
    if not hits:
        return None
    left = min(index % WIDTH for index in hits)
    probe = 7 * WIDTH + left
    return left, int(frame[probe] < frame[probe + 5])


def errors(truth, held):
    if truth is None:
        return float(held is not None), 0.
    if held is None:
        return 1., 1.
    overlap = max(0, 6 - abs(truth[0] - held[0]))
    if not overlap:
        return 1., 1.
    return ((1 - overlap / (12 - overlap)) + float(truth[1] != held[1])) / 2, 0.


def replay(frames, arm):
    if arm not in ARMS:
        raise ValueError("unknown policy")
    calls = pixels = 0
    brightness_alerts, prior_light = 0, None
    last_tick, last_cue, held = None, None, None
    error_series, unknown_series = [], []
    for tick, (frame, truth) in enumerate(frames):
        cue = periphery(frame)
        light = fmean(cue)
        if prior_light is not None and abs(light - prior_light) >= 24:
            brightness_alerts += 1
        prior_light = light
        if arm == "dense":
            inspect = True
        elif arm in ("fixed", "fixed3"):
            inspect = tick % (15 if arm == "fixed" else 30) == 0
        elif arm == "paced6":
            age = 0 if last_tick is None else (tick - last_tick) / RATE
            inspect = inspection_due(tick / RATE, calls, 6, age, cue, last_cue)
        else:
            # Compare with the last inspected cue to retain gradual changes.
            # One full-frame scan costs the same in every arm.
            age = tick - last_tick if last_tick is not None else 0
            novelty = fmean(abs(a - b) for a, b in zip(cue, last_cue)) if last_cue else 0.
            inspect = calls < 6 and (last_tick is None or age >= 30 or (age >= 4 and novelty >= 4))
        if inspect:
            held = recognize(frame)
            calls += 1
            pixels += len(frame)
            last_tick, last_cue = tick, cue
        error, unknown = errors(truth, held)
        error_series.append(error)
        unknown_series.append(unknown)
    return dict(times=[t / RATE for t in range(len(frames))], errors=error_series,
                unknown=unknown_series, calls=calls, preprocess_pixels=pixels, complete=True,
                brightness_alerts=brightness_alerts)


def fixture_report(compare, margins):
    rows = []
    for family in FAMILIES:
        for variant in (0, 1):
            frames = [render(family, variant, tick) for tick in range(TICKS)]
            for arm in ARMS:
                rows.append(dict(image_id=family, variant=variant, arm=arm, seed=None,
                                 **replay(frames, arm)))
    comparisons = {reference: compare(rows, images=FAMILIES, variants=(0, 1),
                                      arms=dict.fromkeys(ARMS, (None,)), reference=reference,
                                      margins=margins) for reference in ("dense", "fixed")}
    return dict(dataset="constructed byte images, rule-based recognizer", fine_input_pixels=WIDTH * HEIGHT,
                shared_peripheral_pixels_read_per_tick=WIDTH, hardware_cost_by_arm="NOT_MEASURED",
                brightness_alerts={family: [r["brightness_alerts"] for r in rows if
                                   r["arm"] == "dense" and r["image_id"] == family] for family in FAMILIES},
                by_reference=comparisons)
