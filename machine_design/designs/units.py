def mm_to_float(value: str) -> float:
    if not value.endswith("mm"):
        raise Exception("val must end with mm")
    return float(value[:-2])
