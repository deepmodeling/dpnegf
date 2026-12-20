import json
from pathlib import Path

import numpy as np
import pytest
import torch
from dargs.dargs import ArgumentKeyError

from dpnegf.utils.argcheck import normalize_run, validate_energy_options
from dpnegf.utils.energy_grid import build_energy_grid, direct_nodes, fermi_window
from dpnegf.utils.conductance import integrate_conductance


def config(key, energies):
    return {"task_options": {
        "task": "negf",
        "ele_T": 300,
        "unit": "eV",
        "energy_grid": {"method": "direct", key: energies},
        "stru_options": {
            "device": {"id": "4-8"},
            "lead_L": {"id": "0-4", "voltage": 0.0},
            "lead_R": {"id": "8-12", "voltage": 0.0},
        },
        "output_options": {"tc": True},
    }}


@pytest.mark.parametrize("key", ["energies", "enerigies"])
@pytest.mark.parametrize("energies,expected", [([0.125], [0.125]), ([-0.4, -0.03, 0, 0.27], [-0.4, -0.03, 0, 0.27]), ([0.2, -0.1, 0.2], [0.2, -0.1])])
def test_direct_input_generates_exact_runner_grid(key, energies, expected):
    from dpnegf.runner.NEGF import NEGF

    task = normalize_run(config(key, energies))["task_options"]
    assert task["energy_grid"] == {"method": "direct", "energies": expected}
    negf = NEGF.__new__(NEGF)
    negf.scf = False
    for name in ("density", "potential", "current", "lcurrent", "dos", "current_nscf", "ldos", "conductance"):
        setattr(negf, "out_" + name, False)
    negf.out_tc = True
    negf.energy_grid_options = task["energy_grid"]
    negf.generate_energy_grid()
    assert torch.equal(negf.uni_grid, torch.tensor(expected, dtype=torch.float64))
    assert negf.energy_grid is negf.uni_grid
    # The Python API also accepts either spelling without JSON normalization.
    np.testing.assert_array_equal(direct_nodes({key: energies}), expected)


def _chain_runner(tmp_path, energies, outputs, *, scf=False):
    from dptb.nn.build import build_model
    from dpnegf.runner.NEGF import NEGF

    data = Path(__file__).parent / "data/test_negf/test_negf_run"
    chain = json.loads((data / "negf_chain_new.json").read_text())
    raw = config("energies", energies)
    raw["task_options"].update(
        scf=scf,
        e_fermi=chain["task_options"]["e_fermi"],
        density_options={"method": "Fiori", "integrate_way": "direct"},
        output_options=outputs,
        self_energy_options={"numba_jit": False, "parallel": {"n_workers": 1}},
    )
    return NEGF(
        model=build_model(
            checkpoint=str(data / "nnsk_C_new.json"), common_options={"device": "cpu"}
        ),
        structure=str(data / "chain.vasp"),
        AtomicData_options=chain["AtomicData_options"],
        results_path=str(tmp_path),
        **normalize_run(raw)["task_options"],
    )


@pytest.mark.parametrize(
    "outputs", [{"tc": True}, {"dos": True, "ldos": True}], ids=["tc", "dos-ldos"]
)
def test_single_energy_skips_fiori_integration(tmp_path, outputs):
    runner = _chain_runner(tmp_path, [0.125], outputs)
    assert getattr(runner, "density", None) is None
    runner.compute()
    result = runner.out
    np.testing.assert_array_equal(result["energy_grid"], [0.125])
    if outputs.get("tc"):
        # The ideal chain has one open channel at this energy.
        np.testing.assert_allclose(result["T_avg"], [1.0], rtol=0, atol=1e-5)
    else:
        k = str(result["k"][0])
        dos = result["DOS"][k]
        assert dos.shape == (1,) and dos.item() > 0
        torch.testing.assert_close(
            result["LDOS"][k].sum(dim=-1), dos, rtol=1e-6, atol=1e-10
        )


@pytest.mark.parametrize("requirement", ["scf", "density", "potential"])
def test_fiori_initialized_when_required(tmp_path, requirement):
    from dpnegf.negf.density import Fiori

    outputs = {"tc": True}
    if requirement != "scf":
        outputs[requirement] = True
    runner = _chain_runner(tmp_path, [-0.125, 0.125], outputs, scf=requirement == "scf")
    assert isinstance(runner.density, Fiori)
    torch.testing.assert_close(
        runner.density.integrate_range, runner.energy_grid, rtol=0, atol=0
    )


def test_direct_cache_precision_collision_rejected_before_run():
    with pytest.raises(ValueError, match="cache precision"):
        normalize_run(config("energies", [0.1, 0.100000001]))
    with pytest.raises(ValueError, match="cache precision"):
        direct_nodes({"energies": [0.1, 0.100000001]})


@pytest.mark.parametrize("energies", [[], [float("nan")], [float("inf")], [True], ["0.1"], [[0.1]], [None]])
def test_invalid_direct_energies(energies):
    with pytest.raises(ValueError, match="nonempty list of finite numbers"):
        normalize_run(config("energies", energies))


def test_missing_direct_energies():
    raw = config("energies", [])
    del raw["task_options"]["energy_grid"]["energies"]
    with pytest.raises(ArgumentKeyError, match="energies"):
        normalize_run(raw)


@pytest.mark.parametrize("energies", [[0.1], [0.2, -0.1], [-0.1, -0.1]])
def test_direct_conductance_requires_increasing_grid(energies):
    task = config("energies", energies)["task_options"]
    task["output_options"]["conductance"] = True
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_energy_options(task)


def test_direct_conductance_deduplicates_before_validation():
    task = config("energies", [-0.1, -0.1, 0.2])["task_options"]
    task["output_options"]["conductance"] = True
    validate_energy_options(task)
    assert task["energy_grid"]["energies"] == [-0.1, 0.2]


def test_direct_conductance_on_nonuniform_nodes():
    energies = np.array([-0.3, -0.1, -0.02, 0.0, 0.04, 0.15, 0.4])
    grid = build_energy_grid({"method": "direct", "energies": energies.tolist()}, mu=[0.0, 0.05])
    np.testing.assert_array_equal(grid.energies, energies)
    transmission = 1 + energies**2
    results = integrate_conductance(transmission, grid)
    for mu, result in zip([0.0, 0.05], results):
        expected = np.trapz(transmission * fermi_window(energies, mu, 300), energies)
        assert result["G_over_G0"] == pytest.approx(expected)
    assert grid.metadata()["method"] == "direct"
