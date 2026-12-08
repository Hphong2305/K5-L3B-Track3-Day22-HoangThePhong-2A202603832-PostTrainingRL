"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_num(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c và k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []
    for task_id in sorted(a):
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite_num(va) or not _is_finite_num(vb):
            raise ValueError(f"Giá trị của {task_id} phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ của {task_id} phải là str khác rỗng.")
        delta = float(va) - float(vb)
        by_family[fam].append(delta)
        all_deltas.append(delta)

    family_deltas = [by_family[fam] for fam in sorted(by_family)]
    total_ids = len(all_deltas)
    point = sum(all_deltas) / total_ids

    rng = random.Random(seed)
    round_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        round_means.append(total / total_ids)

    round_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point), float(round_means[lo_idx]), float(round_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list hoặc tuple.")
    if not isinstance(k_list, (list, tuple)) or any(type(k) is not int or k < 1 for k in k_list):
        raise ValueError("k_list phải là dãy các int dương.")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list không được chứa giá trị trùng lặp.")
    if not rows:
        return {}

    pair_family: dict[tuple[str, str], str] = {}
    seen_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_sampled: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_greedy: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rows_by_cp: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        cp = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        if not _is_nonempty_str(cp) or not _is_nonempty_str(fam) or not _is_nonempty_str(tid):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        sample_idx = row.get("sample_idx")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        correct = row.get("correct")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        length = row.get("length")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (cp, tid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} thuộc nhiều hơn một họ.")
        pair_family[pair] = fam
        if sample_idx in seen_indices[pair]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho cặp {pair}.")
        seen_indices[pair].add(sample_idx)

        if greedy:
            pair_greedy[pair].append(row)
        else:
            pair_sampled[pair].append(row)
        rows_by_cp[cp].append(row)

    for pair in pair_family:
        sampled = pair_sampled[pair]
        greedy_rows = pair_greedy[pair]
        if not sampled:
            raise ValueError(f"Cặp {pair} thiếu mẫu thường.")
        if len(greedy_rows) != 1:
            raise ValueError(f"Cặp {pair} phải có đúng một mẫu greedy.")
        if any(k > len(sampled) for k in k_list):
            raise ValueError(f"Có k trong k_list vượt số mẫu thường của cặp {pair}.")

    def _aggregate_subset(pairs: list[tuple[str, str]], subset_rows: list[dict]) -> dict:
        out: dict = {}
        n_pairs = len(pairs)
        for k in k_list:
            out[f"pass_at_{k}"] = (
                sum(
                    pass_at_k(len(pair_sampled[p]), sum(r["correct"] for r in pair_sampled[p]), k)
                    for p in pairs
                )
                / n_pairs
            )
        out["greedy_accuracy"] = sum(pair_greedy[p][0]["correct"] for p in pairs) / n_pairs
        n_rows = len(subset_rows)
        out["format_rate"] = sum(1 for r in subset_rows if r["formatted"]) / n_rows
        out["truncation_rate"] = sum(1 for r in subset_rows if r["truncated"]) / n_rows
        out["mean_length"] = sum(r["length"] for r in subset_rows) / n_rows
        return out

    result: dict = {}
    for cp in sorted(rows_by_cp):
        cp_rows = rows_by_cp[cp]
        cp_pairs = [p for p in pair_family if p[0] == cp]
        entry = _aggregate_subset(cp_pairs, cp_rows)
        fams = sorted({pair_family[p] for p in cp_pairs})
        by_family: dict = {}
        for fam in fams:
            fam_pairs = [p for p in cp_pairs if pair_family[p] == fam]
            fam_rows = [r for r in cp_rows if r["family"] == fam]
            by_family[fam] = _aggregate_subset(fam_pairs, fam_rows)
        entry["by_family"] = by_family
        result[cp] = entry
    return result
