"""Fixed engineering units matching src/affect-n2-unit-scaling.ts; no fitted state."""
import math

INPUT_UNITS = "physical-units-v1"
DIMENSIONS = {"native19": 19, "B12": 12, "D6": 6, "E64": 64, "T15": 15}
B12_CENTERS = (0, 0, 0, 0, -28, 0, 0, 0, 0, 0, 0, 4.5)
B12_SCALES = (12, 12, 12, 12, 5, 5, 5, 5, 2, 1, 1, 1.5)


def scale_masked_values(group, values, mask):
    if group not in DIMENSIONS or len(values) != DIMENSIONS[group] or len(mask) != len(values):
        raise ValueError("N2_INPUT_UNITS")
    result = []
    for i, (value, present) in enumerate(zip(values, mask, strict=True)):
        if type(value) not in (int, float) or not math.isfinite(value) or type(present) is not bool:
            raise ValueError("N2_INPUT_UNITS")
        converted = ((value - B12_CENTERS[i]) / B12_SCALES[i] if group == "B12" else value) if present else 0.0
        if not math.isfinite(converted):
            raise ValueError("N2_INPUT_UNITS")
        result.append(converted)
    return result
