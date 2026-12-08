import os
import sys
from bisect import bisect_right


def dp_by_weight(items, cap, total_value):
    # Packed DP: chunk c of the big integer P holds the best value within
    # capacity c, in B bits with the top bit as a guard.  One item update
    # is a shift, an add and a SWAR per-chunk maximum, all in C.
    bits = total_value.bit_length() + 1
    mask = (1 << (bits * (cap + 1))) - 1
    ones = mask // ((1 << bits) - 1)
    guard = ones << (bits - 1)
    packed = 0
    for w, v in items:
        cand = ((packed + v * ones) << (w * bits)) & mask
        top = ((packed | guard) - cand) & guard
        sel = top - (top >> (bits - 1))
        packed = (packed & sel) | (cand & ~sel)
    return (packed >> (bits * cap)) & ((1 << bits) - 1)


def dp_by_value(items, cap, total_value, total_weight):
    # Packed DP: chunk x holds the least weight achieving value x (or a
    # sentinel above cap when unreachable / too heavy).  SWAR per-chunk
    # minimum; the guard bit keeps chunks from borrowing into each other.
    bits = (cap + total_weight + 1).bit_length() + 1
    mask = (1 << (bits * (total_value + 1))) - 1
    ones = mask // ((1 << bits) - 1)
    guard = ones << (bits - 1)
    sentinel = cap + 1
    packed = sentinel * (ones - 1)
    low_cache = {}
    for w, v in items:
        low = low_cache.get(v)
        if low is None:
            low = sentinel * (ones ^ ((ones << (v * bits)) & mask))
            low_cache[v] = low
        cand = (((packed + w * ones) << (v * bits)) & mask) | low
        top = ((packed | guard) - cand) & guard
        sel = top - (top >> (bits - 1))
        packed = (cand & sel) | (packed & ~sel)
    data = packed.to_bytes((bits * (total_value + 1) + 7) // 8, "little")
    chunk_mask = (1 << bits) - 1
    width = (bits + 7) // 8 + 1
    for value in range(total_value, -1, -1):
        bit = bits * value
        byte = bit // 8
        chunk = (int.from_bytes(data[byte:byte + width], "little")
                 >> (bit % 8)) & chunk_mask
        if chunk <= cap:
            return value
    return 0


def pareto(items, cap):
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(x + w, y + v) for x, y in pairs if x + w <= cap]
    pairs.sort()
    weights = []
    values = []
    best = -1
    for x, y in pairs:
        if y > best:
            weights.append(x)
            values.append(y)
            best = y
    return weights, values


def meet_in_the_middle(items, cap):
    half = len(items) // 2
    a_weights, a_values = pareto(items[:half], cap)
    b_weights, b_values = pareto(items[half:], cap)
    ans = 0
    ceiling = a_values[-1] + b_values[-1]
    for x, y in zip(a_weights, a_values):
        total = y + b_values[bisect_right(b_weights, cap - x) - 1]
        if total > ans:
            ans = total
            if ans == ceiling:
                break
    return ans


def solve_case(items, cap):
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable:
        return 0
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= cap:
        return total_value
    n = len(usable)
    eff_cap = cap if cap < total_weight else total_weight
    cost_weight = n * eff_cap
    cost_value = n * total_value
    cost_mitm = 1 << (n // 2 + 3) if n <= 34 else 1 << 62
    if cost_mitm < cost_weight and cost_mitm < cost_value:
        return meet_in_the_middle(usable, cap)
    if cost_weight <= cost_value:
        if n > eff_cap and cost_weight > 200000:
            # Per weight, only the best cap // w values can ever be taken.
            usable.sort(key=lambda item: (item[0], -item[1]))
            kept = []
            run_weight = -1
            run_count = 0
            for w, v in usable:
                if w != run_weight:
                    run_weight = w
                    run_count = 0
                run_count += 1
                if run_count <= eff_cap // w:
                    kept.append((w, v))
            usable = kept
        return dp_by_weight(usable, eff_cap, total_value)
    return dp_by_value(usable, cap, total_value, total_weight)


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir("/input")[0]
        in_path = "/input/" + name
        out_path = "/output/" + name.rsplit(".", 1)[0] + ".out"
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    answers = []
    if nums:
        pos = 1
        for _ in range(nums[0]):
            count = nums[pos]
            cap = nums[pos + 1]
            pos += 2
            items = list(zip(nums[pos:pos + 2 * count:2],
                             nums[pos + 1:pos + 2 * count:2]))
            pos += 2 * count
            answers.append(solve_case(items, cap))
    with open(out_path, "w") as f:
        if answers:
            f.write("\n".join(map(str, answers)))
            f.write("\n")


if __name__ == "__main__":
    main()
