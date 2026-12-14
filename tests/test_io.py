import pandas as pd

from purchase_intention.utils.io import read_json, write_csv, write_json


def test_csv_is_written_with_lf_line_endings(tmp_path):
    path = tmp_path / "out" / "frame.csv"
    write_csv(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), path)
    assert b"\r\n" not in path.read_bytes()


def test_json_roundtrip_with_lf_line_endings(tmp_path):
    path = tmp_path / "out" / "metrics.json"
    write_json({"pr_auc": 0.74, "modelo": "gradient_boosting"}, path)
    assert b"\r\n" not in path.read_bytes()
    assert read_json(path) == {"pr_auc": 0.74, "modelo": "gradient_boosting"}
