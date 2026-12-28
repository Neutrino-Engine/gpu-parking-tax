"""Run: uv run python scraper/test_preprocess.py"""
import numpy as np
import pandas as pd

from preprocess import long_to_wide


def test_blank_pod_labels_are_kept():
    rows = []
    for ts, uuid, pod in [(0, "a", "p1"), (1, "a", np.nan), (0, "b", np.nan), (1, "b", "")]:
        for metric, value in [("POWER", 70.0 + ts), ("CLOCK", 345.0)]:
            rows.append({"timestamp": ts, "UUID": uuid, "Hostname": "h", "pod": pod,
                         "workload_type": "other", "metric": metric, "value": value})
    wide = long_to_wide(pd.DataFrame(rows))

    assert len(wide) == 4, f"rows with blank labels were dropped: {len(wide)} of 4 left"
    assert wide.groupby("UUID").size().to_dict() == {"a": 2, "b": 2}
    assert wide["POWER"].tolist() == [70.0, 70.0, 71.0, 71.0]
    assert (wide["workload_type"] == "unlabeled").sum() == 3
    assert wide["pod"].notna().sum() == 1


if __name__ == "__main__":
    test_blank_pod_labels_are_kept()
    print("ok")
