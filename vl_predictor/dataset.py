import json
import random
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset


ASCENT_LABELS = {"go": 1, "send": 2, "flash": 3, "onsight": 3}


def is_fake_name(name: str) -> bool:
    clean = re.sub(r"[\s\-_().,]", "", name.strip().lower())
    return clean in ["nn", "nnn", "nnnn", "n.n", "n.n.", "no name", "noname", "??", "???", "project", "nameless"]


def build_dataset(
    ascents_path: str = "data/ascents.jsonl",
    boulders_path: str = "data/boulders.jsonl",
    output_path: str = "data/dataset.pt",
    mode: str = "per_crag",
    negative_sample_ratio: float | None = None,
    seed: int = 42,
):
    boulders_by_id = {}
    with open(boulders_path) as f:
        for line in f:
            b = json.loads(line)
            if is_fake_name(b["boulder_name"]):
                continue
            boulders_by_id[b["boulder_id"]] = b

    climber_ids = set()
    boulder_ids_with_data = set()
    crag_slugs = set()
    sector_keys = set()
    positive_by_pair = {}
    duplicate_positive_rows = 0
    conflicting_positive_pairs = set()
    ascent_type_counts = Counter()
    climber_visited_boulders = defaultdict(set)
    climber_visited_crags = defaultdict(set)

    with open(ascents_path) as f:
        for line in f:
            a = json.loads(line)
            cid = a["climber_id"]
            if not cid:
                continue
            ascent_type = a["ascent_type"]
            if ascent_type == "toprope":
                continue
            if ascent_type not in ASCENT_LABELS:
                continue

            bid = a["boulder_id"]
            if bid not in boulders_by_id:
                continue

            boulder = boulders_by_id[bid]
            country = boulder.get("country") or ""
            crag_slug = boulder["crag_slug"]
            crag = f"{country}/{crag_slug}" if country else crag_slug
            sector = boulder.get("sector_slug") or ""
            sector_key = (crag, sector)

            climber_ids.add(cid)
            boulder_ids_with_data.add(bid)
            crag_slugs.add(crag)
            sector_keys.add(sector_key)

            climber_visited_boulders[cid].add(bid)
            climber_visited_crags[cid].add(crag)

            ascent_type_counts[ascent_type] += 1
            label = ASCENT_LABELS[ascent_type]
            pair = (cid, bid)
            previous_label = positive_by_pair.get(pair)
            if previous_label is None:
                positive_by_pair[pair] = label
            else:
                duplicate_positive_rows += 1
                if previous_label != label:
                    conflicting_positive_pairs.add(pair)
                positive_by_pair[pair] = max(previous_label, label)

    positives = [
        (cid, bid, label)
        for (cid, bid), label in sorted(positive_by_pair.items())
    ]

    climber_to_idx = {c: i for i, c in enumerate(sorted(climber_ids))}
    boulder_to_idx = {b: i for i, b in enumerate(sorted(boulder_ids_with_data))}
    crag_to_idx = {c: i for i, c in enumerate(sorted(crag_slugs))}

    boulder_to_crag = {
        bid: (
            f"{boulders_by_id[bid]['country']}/{boulders_by_id[bid]['crag_slug']}"
            if boulders_by_id[bid].get("country")
            else boulders_by_id[bid]["crag_slug"]
        )
        for bid in boulder_ids_with_data
    }

    crag_to_boulders = defaultdict(list)
    for bid in boulder_ids_with_data:
        crag_to_boulders[boulder_to_crag[bid]].append(bid)

    n_climbers = len(climber_to_idx)
    n_boulders = len(boulder_to_idx)

    print(f"Climbers: {n_climbers}, Boulders: {n_boulders}, Crags: {len(crag_to_idx)}")
    print(f"Positive samples: {len(positives)}")
    print(
        "Deduplicated positive ascents: "
        f"removed_rows={duplicate_positive_rows}, "
        f"conflicting_pairs={len(conflicting_positive_pairs)}"
    )
    label_counts = defaultdict(int)
    for _, _, lbl in positives:
        label_counts[lbl] += 1
    print(
        f"Raw ascent types: go={ascent_type_counts['go']}, send={ascent_type_counts['send']}, "
        f"flash={ascent_type_counts['flash']}, onsight={ascent_type_counts['onsight']}"
    )
    print(
        f"Label distribution: fail={label_counts[1]}, "
        f"send={label_counts[2]}, flash={label_counts[3]}"
    )

    # Build positive samples as tensors
    p_climber = torch.tensor([climber_to_idx[c] for c, _, _ in positives], dtype=torch.long)
    p_boulder = torch.tensor([boulder_to_idx[b] for _, b, _ in positives], dtype=torch.long)
    p_label = torch.tensor([l for _, _, l in positives], dtype=torch.long)

    # Build negative samples: exact uniform sample without replacement over all
    # unvisited candidate pairs (or all pairs when negative_sample_ratio is None).
    max_negatives = None
    if negative_sample_ratio is not None:
        max_negatives = max(0, int(len(positives) * negative_sample_ratio))

    sorted_climbers = sorted(climber_ids)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if mode == "per_crag" and max_negatives is not None:
        # Pre-convert crag boulder lists to boulder indices for fast sampling.
        crag_to_boulder_idxs = {
            c: sorted(boulder_to_idx[bid] for bid in bids)
            for c, bids in crag_to_boulders.items()
        }
        climber_weights = []
        climber_crag_lists = []
        for cid in sorted_climbers:
            c_list = sorted(climber_visited_crags[cid])
            total_in_crags = sum(len(crag_to_boulder_idxs[c]) for c in c_list)
            w = total_in_crags - len(climber_visited_boulders[cid])
            climber_weights.append(w)
            climber_crag_lists.append(c_list)

        negative_candidates = sum(climber_weights)
        n_target = min(negative_candidates, max_negatives)
        n_climber_arr = np.empty(n_target, dtype=np.int64)
        n_boulder_arr = np.empty(n_target, dtype=np.int64)

        remaining_draw = n_target
        remaining_total = negative_candidates
        offset = 0

        for cid, w, c_list in zip(sorted_climbers, climber_weights, climber_crag_lists):
            if remaining_draw <= 0:
                break
            if w <= 0:
                continue
            if remaining_draw >= remaining_total:
                k = w
            elif remaining_total == w:
                k = remaining_draw
            else:
                k = int(np_rng.hypergeometric(w, remaining_total - w, remaining_draw))
            remaining_total -= w
            remaining_draw -= k
            if k <= 0:
                continue

            ci = climber_to_idx[cid]
            visited_idxs = {boulder_to_idx[b] for b in climber_visited_boulders[cid]}
            crag_lists = [crag_to_boulder_idxs[c] for c in c_list]
            total_in_crags = w + len(visited_idxs)

            if k >= 0.35 * w or len(visited_idxs) >= 0.5 * total_in_crags:
                unvisited = [
                    bi for blist in crag_lists for bi in blist if bi not in visited_idxs
                ]
                chosen = rng.sample(unvisited, k)
            else:
                # Rejection sampling from the union of disjoint crag lists.
                cum_sizes = []
                acc = 0
                for blist in crag_lists:
                    acc += len(blist)
                    cum_sizes.append(acc)
                picked = set()
                chosen = []
                while len(chosen) < k:
                    r = rng.randrange(total_in_crags)
                    # Find which crag list contains r (usually 1-5 crags per climber).
                    prev_acc = 0
                    for blist, c_acc in zip(crag_lists, cum_sizes):
                        if r < c_acc:
                            bi = blist[r - prev_acc]
                            break
                        prev_acc = c_acc
                    if bi not in visited_idxs and bi not in picked:
                        picked.add(bi)
                        chosen.append(bi)

            n_climber_arr[offset:offset + k] = ci
            n_boulder_arr[offset:offset + k] = chosen
            offset += k

        assert offset == n_target, f"Expected {n_target} negative samples, got {offset}"
        n_climber_t = torch.from_numpy(n_climber_arr)
        n_boulder_t = torch.from_numpy(n_boulder_arr)
        n_label = torch.zeros(n_target, dtype=torch.long)
    else:
        n_climber_list = []
        n_boulder_list = []
        negative_candidates = 0

        def add_negative(ci: int, bi: int) -> None:
            nonlocal negative_candidates
            negative_candidates += 1
            if max_negatives is None:
                n_climber_list.append(ci)
                n_boulder_list.append(bi)
                return
            if len(n_climber_list) < max_negatives:
                n_climber_list.append(ci)
                n_boulder_list.append(bi)
                return
            replacement_idx = rng.randrange(negative_candidates)
            if replacement_idx < max_negatives:
                n_climber_list[replacement_idx] = ci
                n_boulder_list[replacement_idx] = bi

        if mode == "per_crag":
            for cid in sorted_climbers:
                ci = climber_to_idx[cid]
                visited = climber_visited_boulders[cid]
                crags = climber_visited_crags[cid]

                candidate_boulders = set()
                for crag in crags:
                    candidate_boulders.update(crag_to_boulders[crag])

                for bid in sorted(candidate_boulders - visited):
                    add_negative(ci, boulder_to_idx[bid])
        else:
            all_boulder_idxs = list(range(n_boulders))
            for cid in sorted_climbers:
                ci = climber_to_idx[cid]
                visited = {boulder_to_idx[b] for b in climber_visited_boulders[cid]}

                for bi in all_boulder_idxs:
                    if bi not in visited:
                        add_negative(ci, bi)

        n_climber_t = torch.tensor(n_climber_list, dtype=torch.long)
        n_boulder_t = torch.tensor(n_boulder_list, dtype=torch.long)
        n_label = torch.zeros(len(n_climber_list), dtype=torch.long)

    print(
        f"Negative candidates: {negative_candidates}, "
        f"samples_saved={len(n_climber_t)}"
    )

    sector_to_idx = {key: i for i, key in enumerate(sorted(sector_keys))}
    # Map boulder_idx → crag_idx / sector_idx for hierarchical priors.
    sorted_boulders = sorted(boulder_to_idx.items(), key=lambda kv: kv[1])
    boulder_crag_idx = torch.tensor(
        [crag_to_idx[boulder_to_crag[bid]] for bid, _ in sorted_boulders],
        dtype=torch.long,
    )
    boulder_sector_idx = torch.tensor(
        [
            sector_to_idx[(boulder_to_crag[bid], boulders_by_id[bid].get("sector_slug") or "")]
            for bid, _ in sorted_boulders
        ],
        dtype=torch.long,
    )
    print(f"Sectors: {len(sector_to_idx)}")

    torch.save(
        {
            "p_climber": p_climber,
            "p_boulder": p_boulder,
            "p_label": p_label,
            "n_climber": n_climber_t,
            "n_boulder": n_boulder_t,
            "n_label": n_label,
            "climber_to_idx": climber_to_idx,
            "boulder_to_idx": boulder_to_idx,
            "crag_to_idx": crag_to_idx,
            "sector_to_idx": sector_to_idx,
            "boulder_crag_idx": boulder_crag_idx,
            "boulder_sector_idx": boulder_sector_idx,
            "n_climbers": n_climbers,
            "n_boulders": n_boulders,
            "n_crags": len(crag_to_idx),
            "n_sectors": len(sector_to_idx),
        },
        output_path,
    )
    print(f"Dataset saved to {output_path}")


class BoulderingDataset(Dataset):
    def __init__(self, dataset_path: str = "data/dataset.pt"):
        data = torch.load(dataset_path, weights_only=True)

        self.p_climber = data["p_climber"]
        self.p_boulder = data["p_boulder"]
        self.p_label = data["p_label"]
        self.n_climber = data["n_climber"]
        self.n_boulder = data["n_boulder"]

        self.n_pos = len(self.p_climber)
        self.n_neg = len(self.n_climber)
        self.total = self.n_pos + self.n_neg

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        if idx < self.n_pos:
            return (
                self.p_climber[idx],
                self.p_boulder[idx],
                self.p_label[idx],
            )
        else:
            ni = idx - self.n_pos
            return (
                self.n_climber[ni],
                self.n_boulder[ni],
                torch.tensor(0, dtype=torch.long),
            )
