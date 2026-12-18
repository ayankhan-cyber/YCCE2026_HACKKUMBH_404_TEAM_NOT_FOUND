"""Deterministic, leakage-checked DSBI train/validation/test split builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random


VALID_SPLIT_MODES = ("book_disjoint", "page_disjoint")


@dataclass(frozen=True)
class DSBIPageRecord:
    """Metadata and file paths for one DSBI scanned page (recto + verso)."""

    page_id: str
    book_name: str
    relative_page_path: str
    original_image_path: Path
    recto_image_path: Path
    recto_annotation_path: Path
    verso_image_path: Path
    verso_annotation_path: Path
    upstream_split: str  # 'train' or 'test'


@dataclass(frozen=True)
class DSBISplitReport:
    """Split pages plus explicit leakage and dataset-limitation diagnostics."""

    mode: str
    seed: int
    train_pages: tuple[DSBIPageRecord, ...]
    val_pages: tuple[DSBIPageRecord, ...]
    test_pages: tuple[DSBIPageRecord, ...]
    train_books: tuple[str, ...]
    val_books: tuple[str, ...]
    test_books: tuple[str, ...]
    page_overlap_train_val: int
    page_overlap_train_test: int
    page_overlap_val_test: int
    book_overlap_train_val: tuple[str, ...]
    book_overlap_train_test: tuple[str, ...]
    book_overlap_val_test: tuple[str, ...]
    limitations: tuple[str, ...]


def _read_split_file(split_file: Path) -> list[str]:
    if not split_file.exists():
        raise FileNotFoundError(f"DSBI split file not found: {split_file}")
    lines = [
        ln.strip().replace("\\", "/")
        for ln in split_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not lines:
        raise ValueError(f"DSBI split file is empty: {split_file}")
    return lines


def _build_page_record(
    dataset_root: Path,
    rel_page: str,
    upstream_split: str,
) -> DSBIPageRecord:
    data_dir = dataset_root / "data"
    orig_img = data_dir / rel_page
    if not orig_img.exists():
        raise FileNotFoundError(
            f"Referenced {upstream_split} image missing: {orig_img}"
        )

    stem = orig_img.stem
    parent = orig_img.parent
    recto_img = parent / f"{stem}+recto.jpg"
    recto_txt = parent / f"{stem}+recto.txt"
    verso_img = parent / f"{stem}+verso.jpg"
    verso_txt = parent / f"{stem}+verso.txt"

    for req in (recto_img, recto_txt, verso_img, verso_txt):
        if not req.exists():
            raise FileNotFoundError(
                f"Expected paired DSBI file missing for '{rel_page}': {req}"
            )

    book_name = Path(rel_page).parts[0]
    return DSBIPageRecord(
        page_id=rel_page,
        book_name=book_name,
        relative_page_path=rel_page,
        original_image_path=orig_img,
        recto_image_path=recto_img,
        recto_annotation_path=recto_txt,
        verso_image_path=verso_img,
        verso_annotation_path=verso_txt,
        upstream_split=upstream_split,
    )


def discover_dsbi_pages(dataset_root: str | Path) -> tuple[list[DSBIPageRecord], list[DSBIPageRecord]]:
    """Load and validate upstream train.txt and test.txt page records."""
    root = Path(dataset_root)
    train_rel = _read_split_file(root / "train.txt")
    test_rel = _read_split_file(root / "test.txt")

    overlap = sorted(set(train_rel) & set(test_rel))
    if overlap:
        raise ValueError(
            f"Upstream train.txt and test.txt share pages: {overlap}"
        )

    train_pages = [_build_page_record(root, rel, "train") for rel in train_rel]
    test_pages = [_build_page_record(root, rel, "test") for rel in test_rel]
    return train_pages, test_pages


def _select_val_books(
    book_counts: dict[str, int],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[str, ...]:
    """Deterministically choose subset of books for validation while preserving >=2 train books."""
    books = sorted(book_counts.keys())
    if len(books) < 3:
        raise ValueError(
            f"Need at least 3 training books to hold out validation book(s); found {len(books)}."
        )

    total_pages = sum(book_counts.values())
    target_val = max(1, int(round(total_pages * val_fraction)))

    rng = random.Random(seed)
    shuffled = books[:]
    rng.shuffle(shuffled)

    # Evaluate all subsets of size 1..(len(books)-2) and pick closest to target_val
    best_subset: tuple[str, ...] | None = None
    best_diff: float = float("inf")
    n = len(shuffled)
    for mask in range(1, 1 << n):
        chosen = tuple(sorted(shuffled[i] for i in range(n) if (mask >> i) & 1))
        if len(books) - len(chosen) < 2:
            continue
        count = sum(book_counts[b] for b in chosen)
        diff = abs(count - target_val)
        if diff < best_diff:
            best_diff = float(diff)
            best_subset = chosen

    if best_subset is None:
        raise ValueError("Unable to select a valid book-disjoint validation subset.")
    return best_subset


def build_dsbi_splits(
    dataset_root: str | Path,
    *,
    mode: str = "book_disjoint",
    val_fraction: float = 0.2,
    val_books: tuple[str, ...] | None = None,
    seed: int = 42,
) -> DSBISplitReport:
    """Create deterministic train/val/test splits strictly without test contamination.

    Args:
        dataset_root: Path to ``DSBI-master`` directory containing ``train.txt`` and ``test.txt``.
        mode: ``'book_disjoint'`` holds out entire books from ``train.txt`` for validation
            (zero train-vs-val book leakage). ``'page_disjoint'`` splits pages per book
            (zero page/side leakage, but books overlap between train and val).
        val_fraction: Approximate fraction of training pages allocated to validation.
        val_books: Optional explicit book names (only valid in ``book_disjoint`` mode).
        seed: Random seed for deterministic splitting.
    """
    if mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Invalid split mode '{mode}'; expected one of {VALID_SPLIT_MODES}.")
    if not (0.0 < val_fraction < 0.8):
        raise ValueError("val_fraction must be in (0.0, 0.8).")

    upstream_train, upstream_test = discover_dsbi_pages(dataset_root)

    book_to_pages: dict[str, list[DSBIPageRecord]] = {}
    for rec in upstream_train:
        book_to_pages.setdefault(rec.book_name, []).append(rec)

    limitations: list[str] = []

    if mode == "book_disjoint":
        if val_books is not None:
            unknown = sorted(set(val_books) - set(book_to_pages.keys()))
            if unknown:
                raise ValueError(f"Unknown validation book(s) not in train.txt: {unknown}")
            chosen_val_books = tuple(sorted(set(val_books)))
            if len(chosen_val_books) >= len(book_to_pages):
                raise ValueError("val_books leaves zero books for training.")
        else:
            counts = {b: len(ps) for b, ps in book_to_pages.items()}
            chosen_val_books = _select_val_books(
                counts, val_fraction=val_fraction, seed=seed
            )

        val_set = set(chosen_val_books)
        train_pages = tuple(rec for rec in upstream_train if rec.book_name not in val_set)
        val_pages = tuple(rec for rec in upstream_train if rec.book_name in val_set)

        if len(book_to_pages) <= 4:
            limitations.append(
                f"Upstream train.txt contains only {len(book_to_pages)} books ({len(upstream_train)} pages); "
                f"holding out book(s) {list(chosen_val_books)} yields {len(val_pages)} val pages across "
                f"{len(chosen_val_books)} book(s) and removes those book style(s) from training."
            )
    else:
        if val_books is not None:
            raise ValueError("val_books can only be specified when mode='book_disjoint'.")
        rng = random.Random(seed)
        train_list: list[DSBIPageRecord] = []
        val_list: list[DSBIPageRecord] = []
        for book in sorted(book_to_pages.keys()):
            pages = sorted(book_to_pages[book], key=lambda r: r.page_id)
            rng.shuffle(pages)
            n_val = max(1, int(round(len(pages) * val_fraction)))
            if n_val >= len(pages):
                n_val = len(pages) - 1
            val_list.extend(pages[:n_val])
            train_list.extend(pages[n_val:])
        train_pages = tuple(sorted(train_list, key=lambda r: r.page_id))
        val_pages = tuple(sorted(val_list, key=lambda r: r.page_id))
        limitations.append(
            "mode='page_disjoint' prevents page/side leakage but intentionally shares books between train and val."
        )

    test_pages = tuple(upstream_test)

    train_ids = {p.page_id for p in train_pages}
    val_ids = {p.page_id for p in val_pages}
    test_ids = {p.page_id for p in test_pages}

    train_books = tuple(sorted({p.book_name for p in train_pages}))
    val_books_actual = tuple(sorted({p.book_name for p in val_pages}))
    test_books = tuple(sorted({p.book_name for p in test_pages}))

    book_ov_tv = tuple(sorted(set(train_books) & set(val_books_actual)))
    book_ov_tt = tuple(sorted(set(train_books) & set(test_books)))
    book_ov_vt = tuple(sorted(set(val_books_actual) & set(test_books)))

    if book_ov_tt or book_ov_vt:
        limitations.append(
            "Upstream DSBI test.txt shares 4 books with train.txt "
            f"(train∩test={list(book_ov_tt)}, val∩test={list(book_ov_vt)}); "
            "only the 3 unseen test-only books measure cross-book generalization."
        )

    return DSBISplitReport(
        mode=mode,
        seed=seed,
        train_pages=train_pages,
        val_pages=val_pages,
        test_pages=test_pages,
        train_books=train_books,
        val_books=val_books_actual,
        test_books=test_books,
        page_overlap_train_val=len(train_ids & val_ids),
        page_overlap_train_test=len(train_ids & test_ids),
        page_overlap_val_test=len(val_ids & test_ids),
        book_overlap_train_val=book_ov_tv,
        book_overlap_train_test=book_ov_tt,
        book_overlap_val_test=book_ov_vt,
        limitations=tuple(limitations),
    )
