"""Energy-parallel RGF: numerical equivalence, ordering and state isolation."""

import importlib
import json
import logging
from pathlib import Path
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dpnegf.runner.NEGF import NEGF
from dpnegf.utils import parrallel
from dpnegf.utils.parrallel import RGFProcessPool, RGFWorkerError, _rgf_devices
from dpnegf.utils.argcheck import normalize_run


DATA = Path(__file__).parent / "data/test_negf/test_negf_run"


@pytest.mark.parametrize("devices", [
    [], "cuda:0", [0, 1], ["cpu"], ["cuda"],
    ["cuda:0", "cuda:0"], ["cuda:2"],
])
def test_invalid_devices(monkeypatch, devices):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError):
        _rgf_devices({"devices": devices})


def test_device_options_and_scf_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert _rgf_devices({}) == [torch.device("cpu")]
    assert _rgf_devices({"device": "cuda"}) == [torch.device("cuda")]
    options = {"device": "cpu", "devices": ["cuda:1", "cuda:0"]}
    assert _rgf_devices(options) == [torch.device("cuda:1"), torch.device("cuda:0")]
    with pytest.raises(ValueError, match="scf=false"):
        NEGF(model=SimpleNamespace(device="cpu"), structure=None, ele_T=300,
             scf=True, rgf_options=options,
             energy_grid={"method": "uniform", "emin": -1, "emax": 1, "num_points": 3})


def _protocol_worker(connection, device, spec):
    """Real spawn target for scheduling and process-failure tests."""
    send, recv = parrallel._send_packet, parrallel._recv_packet
    mode = spec.get("mode", "normal")
    if mode == "startup_error":
        send(connection, ("error", "ValueError", "startup failed", "test traceback"))
        connection.close()
        return
    if spec.get("ready_details"):
        send(connection, ("ready", {
            "pid": os.getpid(), "device": str(device),
            "torch_intra_threads": 1, "torch_inter_threads": 1,
            "threadpools": [{"prefix": "test-openblas", "filepath": "/tmp/test-openblas.so"}],
        }))
    else:
        send(connection, ("ready", os.getpid()))
    try:
        while True:
            command, args = recv(connection)
            if command == "close":
                return
            if command == "chunk_size":
                _, prepared_k, prepared_bias = args
                send(connection, ("chunk_size", spec.get("batch", args[0])))
                continue
            index, energies, k, ik, bias, offset, shared_version = args
            assert k == prepared_k
            if bias is None:
                assert prepared_bias is None
            else:
                torch.testing.assert_close(bias, prepared_bias)
            if mode in ("error", "exit"):
                if offset == 0:
                    # The earlier worker never returns; its peer must still be observed.
                    spec["started"].set()
                    spec["never"].wait()
                else:
                    assert spec["started"].wait(10)
                    if mode == "exit":
                        os._exit(7)
                    send(connection, ("error", "RuntimeError", "worker failed", "test traceback"))
                    return
            if mode == "overlap" and ik == 0:
                if offset == 0:
                    assert spec["second_finished"].wait(10), "workers did not overlap"
                elif offset == 2:
                    spec["second_finished"].set()
            send(connection, ("result", index, {
                "T_k": {str(k): [energies]},
                "assignment": {str(k): [(offset, os.getpid(), mp.get_start_method())]},
            }))
    finally:
        connection.close()


def _worker_exit_with_inherited_pipe(connection, device, spec):
    send, recv = parrallel._send_packet, parrallel._recv_packet
    send(connection, ("ready", os.getpid()))
    while True:
        command, args = recv(connection)
        if command == "close":
            return
        if command == "chunk_size":
            send(connection, ("chunk_size", 1))
            continue
        child = os.fork()
        if child == 0:
            spec["release_child"].wait(10)
            spec["child_done_send"].send(True)
            os._exit(0)
        spec["forked"].set()
        os._exit(7)


def test_cli_import_defers_tbtrans_dependencies():
    code = """
import builtins

original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == 'dpnegf.runner.tbtrans_init':
        raise AssertionError('ordinary CLI import must not load TBtrans')
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
import dpnegf.entrypoints.run
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_worker_ready_log_verbosity(monkeypatch, caplog):
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _protocol_worker)
    with caplog.at_level(logging.DEBUG, logger=parrallel.__name__):
        with RGFProcessPool(["cpu"], {"ready_details": True}):
            pass

    records = [
        record for record in caplog.records
        if record.name == parrallel.__name__
        and record.message.startswith("RGF worker pid=")
    ]
    assert len(records) == 2
    summary = next(record for record in records if "torch_threads=" in record.message)
    details = next(record for record in records if "threadpools=" in record.message)
    assert summary.levelno == logging.INFO
    assert "threadpools=" not in summary.message
    assert details.levelno == logging.DEBUG
    assert "test-openblas" in details.message


def test_chunk_progress_is_debug_only(caplog):
    from dpnegf.negf import rgf_solver

    prop = SimpleNamespace(
        rgf_device="cpu",
        lead_L=SimpleNamespace(self_energy=Mock(), se=torch.zeros(1, 1)),
        lead_R=SimpleNamespace(self_energy=Mock(), se=torch.zeros(1, 1)),
        cal_green_function=Mock(),
        release_greenfuncs=Mock(),
    )
    solver = rgf_solver.RGFSolver(prop, {
        "e_batch_size": 1, "block_tridiagonal": True,
        "eta_lead": 1e-5, "eta_device": 0.0,
        "sgf_solver": "Sancho-Rubio", "self_energy_save_path": "",
        "se_cache_format": "h5", "se_info_display": False,
        "gf_cal_mode": "full", "need_trans_eigs": False,
        "trans_eigs_options": {}, "out_dos": False, "out_tc": False,
        "out_current_nscf": False, "out_ldos": False,
    })

    for level, expected_records in ((logging.INFO, 0), (logging.DEBUG, 1)):
        caplog.clear()
        with caplog.at_level(level, logger=rgf_solver.__name__):
            solver.compute_rgf_chunk(torch.tensor([-3.0]), [0, 0, 0], 0, None)
        records = [
            record for record in caplog.records
            if "computing green's functions on cpu for chunk" in record.message
        ]
        assert len(records) == expected_records
        if records:
            assert records[0].levelno == logging.DEBUG


def test_spawn_pool_overlaps_orders_and_reuses_workers(monkeypatch):
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _protocol_worker)
    spec = {"mode": "overlap", "batch": 2,
            "second_finished": mp.get_context("spawn").Event()}
    with RGFProcessPool(["cpu", "cpu"], spec) as pool:
        pids = pool.worker_pids.copy()
        assert len(set(pids)) == 2
        assert os.getpid() not in pids
        out = {}
        for ik, k in enumerate(([0, 0, 0], [0.5, 0, 0])):
            pool.run_energy_loop(torch.arange(7), k, ik, None, out)
            assert pool.worker_pids == pids
            torch.testing.assert_close(torch.cat(out["T_k"][str(k)]), torch.arange(7))
            assignments = out["assignment"][str(k)]
            assert [offset for offset, _pid, _method in assignments] == [0, 2, 4, 6]
            assert all(pid in pids and method == "spawn"
                       for _offset, pid, method in assignments)
        assert all(process.is_alive() for process in pool.processes)
    assert pool.closed
    assert all(not process.is_alive() and process.exitcode == 0 for process in pool.processes)
    assert all(connection.closed for connection in pool.connections)
    assert all(not thread.is_alive()
               for thread in pool.receiver_threads + pool.process_watchers)
    with pytest.raises(RuntimeError, match="closed"):
        pool.run_energy_loop(torch.arange(1), [0, 0, 0], 0, None, {})


@pytest.mark.parametrize("mode", ["error", "exit"])
def test_failure_terminates_hung_peer(monkeypatch, mode):
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _protocol_worker)
    context = mp.get_context("spawn")
    pool = RGFProcessPool(["cpu", "cpu"], {
        "mode": mode, "batch": 1, "started": context.Event(), "never": context.Event()})
    started = time.monotonic()
    with pytest.raises(RGFWorkerError, match="worker failed|exit-code=7"):
        pool.run_energy_loop(torch.arange(3), [0, 0, 0], 0, None, {})
    assert time.monotonic() - started < 10
    assert pool.closed
    assert all(not process.is_alive() for process in pool.processes)
    assert all(connection.closed for connection in pool.connections)
    assert all(not thread.is_alive()
               for thread in pool.receiver_threads + pool.process_watchers)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
@pytest.mark.parametrize(
    "monitor", ["native", "no_waitid"] if hasattr(os, "waitid") else ["native"],
)
def test_process_sentinel_detects_exit_when_descendant_holds_pipe(monkeypatch, monitor):
    if monitor == "no_waitid":
        monkeypatch.delattr(os, "waitid")
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _worker_exit_with_inherited_pipe)
    context = mp.get_context("spawn")
    child_done_recv, child_done_send = context.Pipe(duplex=False)
    spec = {
        "release_child": context.Event(),
        "forked": context.Event(),
        "child_done_send": child_done_send,
    }
    pool = RGFProcessPool(["cpu"], spec, startup_timeout=5, task_timeout=5)
    started = time.monotonic()
    try:
        with pytest.raises(RGFWorkerError, match="exit-code=7.*task=0"):
            pool.run_energy_loop(torch.arange(1), [0, 0, 0], 0, None, {})
        assert time.monotonic() - started < 2
        assert not pool.process_watchers[0].is_alive()
    finally:
        spec["release_child"].set()
        assert spec["forked"].is_set()
        assert child_done_recv.poll(5)
        assert child_done_recv.recv()
        child_done_recv.close()


def test_startup_failure_cleans_up_workers(monkeypatch):
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _protocol_worker)
    children_before = {process.pid for process in mp.active_children()}
    with pytest.raises(RGFWorkerError, match="startup failed"):
        RGFProcessPool(["cpu", "cpu"], {"mode": "startup_error"})
    assert {process.pid for process in mp.active_children()} == children_before


def test_real_cache_solver_reports_missing_cache_and_reaps_workers(tmp_path):
    # A worker can start and report a numerical/cache error using only these
    # settings, without a model, NEGF runner, or model-backed Hamiltonian.
    spec = {
        "default_dtype": torch.float64,
        "options": {"e_batch_size": 1, "block_tridiagonal": True,
                    "eta_lead": 1e-5, "sgf_solver": "Sancho-Rubio",
                    "self_energy_save_path": str(tmp_path),
                    "se_cache_format": "h5", "se_info_display": False},
        "hamiltonian": {"cache_path": str(tmp_path), "device_norbs": [1]},
        "device": {"results_path": str(tmp_path), "e_T": 300,
                   "chemiPot": {"lead_L": 0., "lead_R": 0.}, "E_ref": 0.},
        "leads": {name: {"voltage": 0., "e_T": 300, "efermi": 0., "E_ref": 0.}
                  for name in ("lead_L", "lead_R")},
    }
    pool = RGFProcessPool(["cpu", "cpu"], spec)
    with pytest.raises(RGFWorkerError, match="FileNotFoundError.*HS_device"):
        pool.run_energy_loop(torch.arange(3), [0, 0, 0], 0, None, {})
    assert pool.closed
    assert all(not process.is_alive() for process in pool.processes)


def test_auto_batches_use_every_selected_device(monkeypatch):
    monkeypatch.setattr(parrallel, "_rgf_worker_main", _protocol_worker)
    with RGFProcessPool(["cpu"] * 4, {}) as pool:
        out = {}
        k = [0, 0, 0]
        pool.run_energy_loop(torch.arange(5), k, 0, None, out)
        assignments = out["assignment"][str(k)]
        assert [offset for offset, _pid, _method in assignments] == list(range(5))
        assert all(pid in pool.worker_pids and method == "spawn"
                   for _offset, pid, method in assignments)
        assert {pid for _offset, pid, _method in assignments} == set(pool.worker_pids)
        torch.testing.assert_close(torch.cat(out["T_k"][str(k)]), torch.arange(5))


@pytest.mark.parametrize("backend", [
    "cpu_workers",
    pytest.param("cuda", marks=pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")),
])
@pytest.mark.parametrize("mode,batch", [("full", 2), ("transmission_only", 1), ("dense", None)])
def test_parallel_runner_matches_serial(tmp_path, monkeypatch, backend, mode, batch):
    from dpnegf.entrypoints.run import run

    if backend == "cpu_workers" and parrallel.cpu_count() < 2:
        pytest.skip("requires two CPUs in the process affinity/cgroup budget")

    module = importlib.import_module("dpnegf.runner.NEGF")
    raw = json.loads((DATA / "negf_chain_new.json").read_text())
    raw["structure"] = str(DATA / "chain.vasp")
    raw["device"] = "cpu"
    task = raw["task_options"]
    for key in list(task):
        if key.startswith("out_") or key in ("emin", "emax", "espacing", "sgf_solver"):
            task.pop(key)
    task.update(
        block_tridiagonal=mode != "dense",
        btd_initialization="dense" if mode == "dense" else "direct",
        energy_grid={"method": "uniform", "emin": -.07, "emax": .07, "num_points": 7},
        output_options=({"tc": True} if mode == "transmission_only" else {
            "tc": True, "dos": True, "ldos": True,
            "trans_eigvals": True, "trans_eigchannel": True}),
        trans_eigs_options={"n_channels": 1},
        rgf_options={"device": "cpu", "e_batch_size": batch},
        self_energy_options={"numba_jit": False,
                             "parallel": {"n_workers": 1, "blas_threads": 1},
                             "cache": {"save_path": str(tmp_path / "se")}},
    )
    if mode == "full":
        # Two transverse k points exercise H/S refresh and pool reuse in NEGF itself.
        task["stru_options"].update(pbc=[True, False, False], kmesh=[2, 1, 1])

    def execute(name):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(raw))
        run(str(path), str(DATA / "nnsk_C_new.json"), str(DATA / "chain.vasp"),
            str(tmp_path / name), None)
        return torch.load(tmp_path / name / "results/negf.out.pth", weights_only=False)

    serial = execute("serial")
    task["self_energy_options"]["cache"]["use_saved"] = True
    # Compare the scheduling using identical Hamiltonian and self-energy caches.
    task["hs_cache"] = {"use_saved": True, "save_path": str(tmp_path / "serial/results")}
    if backend == "cuda":
        task["rgf_options"]["devices"] = ["cuda:0", "cuda:1"]
        assert normalize_run(raw)["task_options"]["rgf_options"]["devices"] == [
            "cuda:0", "cuda:1"]
    else:
        task["rgf_options"].update(cpu_workers=2, e_batch_size=1)
        assert normalize_run(raw)["task_options"]["rgf_options"]["cpu_workers"] == 2

    pools = []
    original_init = RGFProcessPool.__init__
    shared_module = importlib.import_module("dpnegf.utils.rgf_shared")
    publications = []
    original_publish = shared_module.SharedHS.publish.__func__

    def record_publication(cls, *args, **kwargs):
        shared = original_publish(cls, *args, **kwargs)
        publications.append((shared.version, shared.descriptor["name"]))
        return shared

    monkeypatch.setattr(shared_module.SharedHS, "publish", classmethod(record_publication))

    def record_pool(self, devices, spec, **kwargs):
        # Nothing in this specification can carry the runner or a neural model.
        assert spec["default_dtype"] == torch.float64
        assert set(spec) == {"default_dtype", "options", "hamiltonian", "device", "leads"}
        assert set(spec["hamiltonian"]) == {
            "cache_path", "device_norbs", "input_orbital_mapping"}
        original_init(self, devices, spec, **kwargs)
        pools.append(self)

    calls = []
    original_loop = RGFProcessPool.run_energy_loop

    def record_loop(self, grid, k, ik, bias, out):
        calls.append((id(self), tuple(self.worker_pids), ik))
        return original_loop(self, grid, k, ik, bias, out)

    monkeypatch.setattr(RGFProcessPool, "__init__", record_pool)
    monkeypatch.setattr(RGFProcessPool, "run_energy_loop", record_loop)
    parallel = execute("parallel")
    assert len(pools) == 1
    assert len(set(pools[0].worker_pids)) == 2
    if backend == "cpu_workers":
        assert pools[0].devices == [torch.device("cpu"), torch.device("cpu")]
        assert pools[0].share_cpu_hs
        assert [version for version, _name in publications] == list(
            range(1, len(serial["k"]) + 1))
        for _version, name in publications:
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)
        assert all(info["torch_intra_threads"] == 1
                   and info["torch_inter_threads"] == 1
                   and all(pool["num_threads"] == 1
                           for pool in info["threadpools"])
                   for info in pools[0].worker_info)
        assert pools[0]._owner_regions == []
    else:
        assert pools[0].devices == module._rgf_devices(task["rgf_options"])
    assert all(not process.is_alive() and process.exitcode == 0
               for process in pools[0].processes)
    assert len(serial["k"]) == (2 if mode == "full" else 1)
    assert calls == [(id(pools[0]), tuple(pools[0].worker_pids), ik)
                     for ik in range(len(serial["k"]))]
    for key in ("T_avg", "energy_grid"):
        torch.testing.assert_close(parallel[key], serial[key], atol=1e-9, rtol=1e-8)
    for kpoint in serial["k"]:
        k = str(kpoint)
        for key in ("T_k", "DOS", "LDOS"):
            if key in serial:
                torch.testing.assert_close(parallel[key][k], serial[key][k], atol=1e-9, rtol=1e-8)
        if mode != "transmission_only":
            for key in ("trans_eigvals", "trans_eigchannel"):
                assert len(parallel[key][k]) == 7
                for index, (a, b) in enumerate(zip(parallel[key][k], serial[key][k])):
                    torch.testing.assert_close(a["energy"], b["energy"])
                    if key == "trans_eigchannel":
                        assert a["path"] == b["path"]
                        assert a["path"].endswith(f"e{index:08d}.pth")
                        a = torch.load(tmp_path / "parallel/results" / a["path"], weights_only=False)
                        b = torch.load(tmp_path / "serial/results" / b["path"], weights_only=False)
                        ca, cb = a["coefficients"], b["coefficients"]
                        torch.testing.assert_close(ca @ ca.mH, cb @ cb.mH, atol=1e-8, rtol=1e-7)
                    torch.testing.assert_close(a["tau_all"], b["tau_all"], atol=1e-9, rtol=1e-8)
