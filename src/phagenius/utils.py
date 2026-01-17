from pathlib import Path


def calculate_gc(seq) -> float:
    seq_str = str(seq).upper()
    if not seq_str:
        return 0.0
    gc_count = seq_str.count("G") + seq_str.count("C")
    return (gc_count / len(seq_str)) * 100.0


def get_feature_sequence(feature, record) -> str | None:
    if feature.location is None:
        return None
    try:
        return str(feature.location.extract(record).seq)
    except Exception:
        return None


def check_genome_exists(accession: str, search_dirs: list[Path]) -> bool:
    if not accession:
        return False
    for directory in search_dirs:
        if not directory.exists():
            continue
        for ext in (".fna", ".fa", ".fasta", ".gb", ".gbk"):
            candidate = directory / f"{accession}{ext}"
            if candidate.exists():
                return True
    return False
