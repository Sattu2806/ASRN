"""Parameter-budget helpers so methods are compared at equal storage."""


def dense_params(out_f: int, in_f: int, layers: int) -> int:
    return layers * out_f * in_f


def independent_params(out_f: int, in_f: int, layers: int, r: int) -> int:
    return layers * r * (out_f + in_f)


def shared_params(out_f: int, in_f: int, layers: int, k: int) -> int:
    return out_f * k + layers * k * in_f


def rank_for_budget(out_f: int, in_f: int, layers: int, budget: int) -> int:
    return max(1, budget // (layers * (out_f + in_f)))


def shared_rank_for_budget(out_f: int, in_f: int, layers: int, budget: int) -> int:
    return max(1, min(out_f, budget // (out_f + layers * in_f)))
