import json

import matplotlib
import pytest

from bhumi import notebook, science
from bhumi.releases.dr4 import DR4Release

matplotlib.use("Agg")


def _code_cells(nb_json: str) -> list[str]:
    nb = json.loads(nb_json)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("fold", [None, 0])
def test_dr4_notebook_executes(dr4_root, dr4_ids, monkeypatch, fold):
    """Run every code cell of the generated DR4 notebook against the fixture mirror."""
    import matplotlib.pyplot as plt

    monkeypatch.setenv("BHUMI_DR4_ROOT", str(dr4_root))
    release = DR4Release(dr4_root)
    sid = int(dr4_ids[0])  # has RVS, GSP-Spec, all time series, NSS SB1 + EB periods
    src = science.compute_derived_quantities(release.get_source(sid))
    nb_json = notebook.generate_notebook(release, sid, src, has_6d=src["has_6d"])
    cells = _code_cells(nb_json)
    assert any("get_timeseries" in c for c in cells)
    ns: dict = {}
    for code in cells:
        if fold is not None:
            code = code.replace("FOLD = None", f"FOLD = {fold}")
        exec(compile(code, "<notebook>", "exec"), ns)
    assert ns["release"].name == "dr4" and ns["SOURCE_ID"] == sid
    plt.close("all")


def test_dr3_notebook_compiles_and_uses_datalink(dr3_root, dr3_ids):
    from bhumi.releases.dr3 import DR3Release

    release = DR3Release(dr3_root)
    sid = int(dr3_ids[2])
    src = science.compute_derived_quantities(release.get_source(sid))
    nb_json = notebook.generate_notebook(
        release, sid, src, has_rvs=True, has_xp=True, has_6d=src["has_6d"]
    )
    cells = _code_cells(nb_json)
    for code in cells:
        compile(code, "<notebook>", "exec")
    text = "\n".join(cells)
    assert "launch_job_async" in text and "Gaia.launch_job(" not in text
    assert "datalink_spectrum(" in text and "rvs_mean_spectrum" not in text
    assert "xp_sampled_mean_spectrum" not in text
    assert "galcen_v_sun=[8.4, 251.8, 8.4]" in text
