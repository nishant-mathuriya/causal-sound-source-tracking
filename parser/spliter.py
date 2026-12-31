
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_FRACTIONS: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
DEFAULT_SEEDS: Tuple[int, ...] = (0, 1, 2)


def _interleave_by_room(records: List[Dict], seed: int) -> List[Dict]:

    """
    Produce a room-balanced ordering of clips using round-robin interleaving.

    Any prefix `ordered[:k]` is guaranteed to be balanced across rooms
    (counts across non-exhausted rooms differ by at most 1) and strictly
    nested as `k` increases.
    """

    rng = random.Random(seed)

    by_room: Dict[str, List[Dict]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r["name"]):
        by_room[rec["room_id"]].append(rec)

    room_ids = sorted(by_room.keys())
    rng.shuffle(room_ids)
    for rid in room_ids:
        rng.shuffle(by_room[rid])

    ordered: List[Dict] = []
    while any(by_room[rid] for rid in room_ids):
        for rid in room_ids:
            if by_room[rid]:
                ordered.append(by_room[rid].pop())

    return ordered


def split_train_val(
    dev_train_records: List[Dict],
    val_count: int = 10,
    seed: int = 42,
    room_disjoint: bool = True,
    balance_sites: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split `dev-train` records into `(train_records, val_records)`.

    Args:
        dev_train_records: Output of `coordinator(...)` on dev-train folders.
        val_count        : Target number of validation clips (default 10 of ~90).
        seed             : RNG seed for reproducible tie-breaking / shuffling.
        room_disjoint    : If True (recommended), hold out whole rooms via exact
                           0/1 subset-sum DP to match unseen-room `dev-test`.
                           If False, hold out exactly `val_count` clips balanced
                           across rooms (same rooms appear in train and val).
        balance_sites    : When `room_disjoint=True`, prefer room subsets that
                           include both recording sites ('sony' and 'tau').

    Returns:
        (train_records, val_records)
    """
    n_total = len(dev_train_records)
    if not (0 < val_count < n_total):
        raise ValueError(f"val_count must be in (0, {n_total}), got {val_count}.")

    if not room_disjoint:
        ordered = _interleave_by_room(dev_train_records, seed=seed)
        return ordered[val_count:], ordered[:val_count]

    # Group clips by room in canonical order
    by_room: Dict[str, List[Dict]] = defaultdict(list)
    for rec in sorted(dev_train_records, key=lambda r: r["name"]):
        by_room[rec["room_id"]].append(rec)

    if len(by_room) < 2:
        raise ValueError(
            f"room_disjoint=True requires at least 2 distinct rooms, found {len(by_room)}."
        )

    room_sites = {rid: {r["site"] for r in recs} for rid, recs in by_room.items()}

    rng = random.Random(seed)
    room_ids = sorted(by_room.keys())
    rng.shuffle(room_ids)

    dp: Dict[int, List[str]] = {0: []}
    for rid in room_ids:
        room_size = len(by_room[rid])
        for cur_total, cur_rooms in list(dp.items()):
            new_total = cur_total + room_size
            candidate = cur_rooms + [rid]
            if new_total not in dp:
                dp[new_total] = candidate
            elif balance_sites:
                old_site_cnt = len(set().union(*(room_sites[r] for r in dp[new_total])))
                new_site_cnt = len(set().union(*(room_sites[r] for r in candidate)))
                if new_site_cnt > old_site_cnt:
                    dp[new_total] = candidate

    valid_totals = [t for t in dp if 0 < t < n_total]

    def _subset_rank(total: int) -> Tuple[int, int, int]:
        n_sites = (
            len(set().union(*(room_sites[r] for r in dp[total])))
            if balance_sites
            else 0
        )
        return (abs(total - val_count), -n_sites, total)

    best_total = min(valid_totals, key=_subset_rank)
    val_rooms = set(dp[best_total])

    # Preserve canonical clip-name ordering inside both splits
    sorted_all = sorted(dev_train_records, key=lambda r: r["name"])
    train_records = [r for r in sorted_all if r["room_id"] not in val_rooms]
    val_records = [r for r in sorted_all if r["room_id"] in val_rooms]
    return train_records, val_records


def make_nested_subsets(
    train_records: List[Dict],
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Dict[str, List[Dict]]]:
    """
    Build strictly nested, room-balanced training subsets for RQ1 across seeds.

    Args:
        train_records: Training records returned by `split_train_val(...)`.
        fractions    : Strictly increasing data fractions in (0, 1], e.g.
                       (0.10, 0.25, 0.50, 1.00) -> (8, 20, 40, 80) on 80 clips.
        seeds        : Independent seeds for multi-seed RQ1 runs.

    Returns:
        Nested dict: `subsets[f"seed_{s}"][f"{frac:.2f}"] -> List[Dict]`.
        Every smaller fraction is a strict subset of every larger fraction
        within the same seed.
    """
    n_train = len(train_records)
    if n_train == 0:
        raise ValueError("train_records is empty.")

    fracs = list(fractions)
    if not fracs or any(not (0.0 < f <= 1.0) for f in fracs):
        raise ValueError(f"All fractions must lie in (0, 1], got {fracs}.")
    if fracs != sorted(set(fracs)):
        raise ValueError(f"fractions must be strictly increasing and unique, got {fracs}.")

    counts = [max(1, min(n_train, round(f * n_train))) for f in fracs]

    subsets: Dict[str, Dict[str, List[Dict]]] = {}
    for seed in seeds:
        ordered = _interleave_by_room(train_records, seed=seed)
        seed_key = f"seed_{seed}"
        subsets[seed_key] = {
            f"{frac:.2f}": ordered[:cnt]
            for frac, cnt in zip(fracs, counts)
        }

    return subsets


def verify_splits(
    dev_train_records: List[Dict],
    train_records: List[Dict],
    val_records: List[Dict],
    rq1_subsets: Optional[Dict[str, Dict[str, List[Dict]]]] = None,
    room_disjoint: bool = True,
) -> None:
    """
    Assert zero clip leakage, optional room disjointness, full partition
    coverage, and strict RQ1 nesting. Raises AssertionError on any violation.
    """
    all_names = {r["name"] for r in dev_train_records}
    train_names = {r["name"] for r in train_records}
    val_names = {r["name"] for r in val_records}

    assert train_names.isdisjoint(val_names), "Clip leakage between train and val!"
    assert (train_names | val_names) == all_names, "Train + val does not cover dev-train!"

    if room_disjoint:
        train_rooms = {r["room_id"] for r in train_records}
        val_rooms = {r["room_id"] for r in val_records}
        assert train_rooms.isdisjoint(val_rooms), (
            f"Room leakage detected: {train_rooms & val_rooms}"
        )

    if rq1_subsets is not None:
        for seed_key, frac_map in rq1_subsets.items():
            prev_set: set = set()
            for frac_key in sorted(frac_map.keys(), key=float):
                cur_set = {r["name"] for r in frac_map[frac_key]}
                assert cur_set.issubset(train_names), (
                    f"{seed_key}/{frac_key} contains non-train clips!"
                )
                assert prev_set.issubset(cur_set), (
                    f"Nesting broken in {seed_key} at fraction {frac_key}!"
                )
                prev_set = cur_set


def save_splits(
    save_path: Path,
    train_records: List[Dict],
    val_records: List[Dict],
    rq1_subsets: Dict[str, Dict[str, List[Dict]]],
    meta: Optional[Dict] = None,
) -> None:
    """
    Freeze splits to a portable JSON file storing clip names only (no absolute
    paths), so M1, M2, and M3 always train on identical clip lists across runs.
    """
    payload = {
        "meta": meta or {},
        "train": [r["name"] for r in train_records],
        "val": [r["name"] for r in val_records],
        "rq1": {
            seed_key: {
                frac_key: [r["name"] for r in recs]
                for frac_key, recs in frac_map.items()
            }
            for seed_key, frac_map in rq1_subsets.items()
        },
    }
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_splits(
    split_path: Path,
    dev_train_records: List[Dict],
) -> Tuple[List[Dict], List[Dict], Dict[str, Dict[str, List[Dict]]]]:
    """
    Load a frozen split JSON and resolve clip names back to full record dicts
    from `coordinator(...)`.
    """
    by_name = {r["name"]: r for r in dev_train_records}

    def _resolve(names: Sequence[str]) -> List[Dict]:
        missing = [n for n in names if n not in by_name]
        if missing:
            raise KeyError(f"Saved split references unknown clips: {missing[:5]}")
        return [by_name[n] for n in names]

    with open(split_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    train_records = _resolve(payload["train"])
    val_records = _resolve(payload["val"])
    rq1_subsets = {
        seed_key: {
            frac_key: _resolve(names)
            for frac_key, names in frac_map.items()
        }
        for seed_key, frac_map in payload["rq1"].items()
    }
    return train_records, val_records, rq1_subsets


def summarize_split(name: str, records: List[Dict]) -> str:
    """Format a compact one-line summary of clip count, rooms, sites, and duration."""
    rooms = sorted({r["room_id"] for r in records})
    sites = defaultdict(int)
    for r in records:
        sites[r["site"]] += 1
    # Each label frame is 0.1 s (100 ms)
    minutes = sum(r["n_frames"] for r in records) * 0.1 / 60.0
    site_str = ", ".join(f"{k}:{v}" for k, v in sorted(sites.items()))
    return (
        f"{name:<12} | {len(records):>3} clips | {minutes:>5.1f} min | "
        f"{len(rooms):>2} rooms | sites({site_str})"
    )


if __name__ == "__main__":
    from dataparser import STARSS23, coordinator

    meta_dirs = (Path("metadata_dev/dev-train-sony"), Path("metadata_dev/dev-train-tau"))
    wav_dirs = (Path("mic_dev/dev-train-sony"), Path("mic_dev/dev-train-tau"))

    dev_train = coordinator(meta_dirs, wav_dirs)
    train_recs, val_recs = split_train_val(
        dev_train, val_count=10, seed=42, room_disjoint=True, balance_sites=True
    )
    rq1 = make_nested_subsets(
        train_recs, fractions=DEFAULT_FRACTIONS, seeds=DEFAULT_SEEDS
    )

    verify_splits(dev_train, train_recs, val_recs, rq1, room_disjoint=True)

    print(summarize_split("dev-train", dev_train))
    print(summarize_split("train", train_recs))
    print(summarize_split("val", val_recs))
    for frac_key, recs in rq1["seed_0"].items():
        print(summarize_split(f"rq1 {frac_key}", recs))

    split_file = Path("data/starss23_splits.json")
    save_splits(
        split_file,
        train_recs,
        val_recs,
        rq1,
        meta={"val_count_target": 10, "val_seed": 42, "room_disjoint": True},
    )

    