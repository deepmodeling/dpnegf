"""Run the CNT examples through BandGapCalculator using the CLI input files."""

import argparse
import json
from pathlib import Path

import numpy as np

from dpnegf.runner.band import BandGapCalculator

HERE = Path(__file__).resolve().parent
OUTPUTS = {
    "bandgap": "output_bandgap",
    "effective_mass_only": "output_effective_mass_only",
    "wavefunction": "output_wavefunction",
    "wavefunction_only": "output_recovered",
}


def run_example(name):
    config = json.loads((HERE / f"input_{name}.json").read_text(encoding="utf-8"))
    cache = config["task_options"]["cache_options"]
    results = HERE / OUTPUTS[name] / "results"

    if cache.get("legacy_path"):
        # Resolve the source relative to this example even when launched elsewhere.
        cache["legacy_path"] = str(HERE / cache["legacy_path"])
    if cache.get("mode") != "wavefunction_only":
        config["structure"] = HERE / "cnt7_0_len6.xyz"
        config["checkpoint"] = HERE / "nnenv.cnt.pth"
    calculator = BandGapCalculator(results_path=results, **config)
    return calculator.compute(), results


def print_wavefunctions(manifest, directory):
    print(f"Manifest: {directory / 'manifest.json'}")
    for point in manifest["points"]:
        folder = directory / point["directory"]
        with np.load(folder / "eigenstates.npz", allow_pickle=False) as data:
            weights = data["atomic_weights"]  # rows are atoms, columns are bands
            error = np.max(np.abs(weights.sum(axis=0) - 1.0))
        print(f"  {folder.name}  k={point['kpoint_fractional']}  bands={point['band_indices']}"
              f"  max normalization error={error:.2e}")
        if point["degenerate_groups"]:
            print(f"    Degenerate groups: {point['degenerate_groups']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=OUTPUTS, default="bandgap")
    result, results = run_example(parser.parse_args().example)

    print(f"Gap: {result['signed_gap_eV']:.6f} eV ({result['gap_status']})")
    for edge in ("vbm", "cbm"):
        print(f"{edge.upper()}: {result[edge + '_eV']:.6f} eV at k={result[edge + '_k_fractional']}")
    print(f"Minimum direct gap: {result['minimum_direct_gap_eV']:.6f} eV")
    print(f"Converged: {result['converged']} (tol {result['requested_resolution_eV']} eV)")
    cache = result["cache"]
    print(f"H/S cache hit: {cache['hit']}")
    if cache["status"] == "wavefunction_only":
        print(f"Restored gap and H/S from {cache['source_results']}")
    elif cache["status"] == "legacy_migrated":
        print(f"Reused band edges for local effective masses ({cache['spectrum_migrations']} spectra imported)")
    else:
        print(f"Gap solver: {result['solver']}")
        print(f"Spectrum hits: {cache['spectrum_hits']}, misses: {cache['spectrum_misses']}")
        for level in result["k_convergence"]:
            change = level["max_edge_change_eV"]
            delta = "initial grid" if change is None else f"dE={change:.4f} eV"
            print(f"  nk={level['nk']:>3}  VBM={level['vbm_eV']: .4f}  CBM={level['cbm_eV']: .4f}"
                  f"  {delta}  converged={level['converged']}")
    if "effective_mass" in result:
        mass = result["effective_mass"]
        print(f"Effective mass: {mass['status']}")
        for carrier in ("electron", "hole"):
            item = mass.get(carrier)
            if item and item.get("converged"):
                print(f"  {carrier}: {item['mass_over_m0']:.6g} m0")
    if "wavefunction" in result:
        print_wavefunctions(result["wavefunction"], results / "wavefunctions")


if __name__ == "__main__":
    main()
