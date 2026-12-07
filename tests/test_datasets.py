from experiments.datasets import Files, _subsample


def test_subsample_deterministic_and_spread():
    files = list(range(100))
    s = _subsample(files, 10)
    assert s == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert _subsample(files, None) == files and _subsample(files, 500) == files


def test_files_default_unlabeled():
    ds = Files(["a", "b"])
    assert len(ds) == 2 and ds.labels == [-1, -1]
