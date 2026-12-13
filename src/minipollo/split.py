import math
from pathlib import Path
import json


def split_by_date(records: list[dict], val_frac=0.05, test_frac=0.05) -> tuple[list, list, list]:
    records.sort(key=lambda e: e["Start"])
    oldest_frac = 1 - val_frac - test_frac
    len_recs = len(records)
    len_oldest_frac = math.floor((len_recs*oldest_frac))
    len_val_frac = math.floor((len_recs*val_frac))
    len_test_frac = math.floor((len_recs*test_frac))
    oldest_frac_list = records[0:len_oldest_frac]
    val_frac_list = records[len_oldest_frac:len_oldest_frac+len_val_frac]
    test_frac_list = records[len_oldest_frac +
                             len_val_frac:len_oldest_frac+len_val_frac+len_test_frac]
    return (oldest_frac_list, val_frac_list, test_frac_list)


def write_jsonl(records:  list[dict], path: Path):
    for rec in records:
        rec["Start"] = str(rec["Start"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=4, ensure_ascii=False)
