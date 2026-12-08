"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list hoặc tuple.")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (
            type(label) is not bool
            or type(truncated) is not bool
            or not isinstance(text, str)
            or not isinstance(answer, str)
        ):
            raise ValueError("Thiếu trường hoặc sai kiểu trong dữ liệu false_positive_rates.")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    n_neg = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": weak_fp / n_neg, "strict": strict_fp / n_neg}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list hoặc tuple.")

    id_to_family: dict[str, str] = {}
    dapo_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        cp = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if (
            not _is_nonempty_str(cp)
            or not _is_nonempty_str(fam)
            or not _is_nonempty_str(tid)
            or not isinstance(text, str)
            or not isinstance(answer, str)
            or type(sample_idx) is not int
            or sample_idx < 0
            or type(greedy) is not bool
            or type(truncated) is not bool
        ):
            raise ValueError("Thiếu trường hoặc sai kiểu trong dữ liệu inflation_by_family.")
        if tid in id_to_family and id_to_family[tid] != fam:
            raise ValueError(f"ID {tid} thuộc nhiều hơn một họ.")
        id_to_family[tid] = fam
        if cp == "dapo" and greedy is False:
            dapo_rows.append(row)

    if not dapo_rows:
        return {}

    seen_samples: set[tuple[str, int]] = set()
    by_fam_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in dapo_rows:
        key = (row["id"], row["sample_idx"])
        if key in seen_samples:
            raise ValueError(f"Trùng cặp (id, sample_idx): {key}")
        seen_samples.add(key)
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        by_fam_id[row["family"]][row["id"]].append(delta)

    return {
        fam: sum(sum(deltas) / len(deltas) for deltas in id_map.values()) / len(id_map)
        for fam, id_map in sorted(by_fam_id.items())
    }
