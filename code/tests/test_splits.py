"""Official VTaC split counts and patient disjointness (needs the downloaded CSVs)."""
import pytest

from alarmtriage import config as C

pytestmark = pytest.mark.skipif(not (C.RAW_VTAC / "event_labels.csv").exists(), reason="VTaC not downloaded")


def test_counts():
    from alarmtriage import data_vtac

    df = data_vtac.events()
    assert len(df) == 5037
    assert df.split.value_counts().to_dict() == {"train": 4060, "val": 495, "test": 482}
    assert df.y.sum() == 1441
    assert df[df.split == "test"].y.sum() == 137


def test_patient_disjoint():
    from alarmtriage import data_vtac

    df = data_vtac.events()
    assert (df.groupby("record").split.nunique() == 1).all()


def test_cinc15_vt():
    if not (C.RAW_CINC / "ALARMS").exists():
        pytest.skip("Challenge 2015 not downloaded")
    from alarmtriage import data_cinc15

    df = data_cinc15.events(check_headers=False)
    assert len(df) == 341 and df.y.sum() == 89
