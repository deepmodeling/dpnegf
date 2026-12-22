from typing import Dict, Union
from dargs import Argument, Variant
import logging
from numbers import Number


log = logging.getLogger(__name__)


def common_options():
    doc_device = "The device to run the calculation, choose among `cpu` and `cuda[:int]`, Default: `cpu`"
    doc_dtype = """The digital number's precison, choose among:
                    Default: `float32`
                        - `float32`: indicating torch.float32
                        - `float64`: indicating torch.float64
                """

    doc_seed = "The random seed used to initialize the parameters and determine the shuffling order of datasets. Default: `3982377700`"
    doc_basis = "The atomic orbitals used to construct the basis. e.p. {'A':['2s','2p','s*'],'B':'[3s','3p']}"
    doc_overlap = "Whether to calculate the overlap matrix. Default: False"

    args = [
        Argument("basis", dict, optional=False, doc=doc_basis),
        Argument("overlap", bool, optional=True, default=False, doc=doc_overlap),
        Argument("device", str, optional = True, default="cpu", doc = doc_device),
        Argument("dtype", str, optional = True, default="float32", doc = doc_dtype),
        Argument("seed", int, optional=True, default=3982377700, doc=doc_seed),
    ]

    doc_common_options = ""

    return Argument("common_options", dict, optional=False, sub_fields=args, sub_variants=[], doc=doc_common_options)




def tbtrans_negf():
    doc_scf = "Whether to run a self-consistent (Poisson-NEGF) loop. Default: False (non-self-consistent transport)."
    doc_block_tridiagonal = ("Whether to block-tridiagonalize the device Hamiltonian for "
                             "faster recursive Green's function inversion. Default: False.")
    doc_ele_T = "Electronic temperature in Kelvin. Required."
    doc_unit = "Energy unit used for the energy grid and outputs. Choose 'Hartree' (default) or 'eV'."
    doc_scf_options = "SCF mixing options (only used when `scf` is true)."
    doc_stru_options = "Structure partition and k-mesh options: device region, left/right leads, PBC, k-mesh."
    doc_poisson_options = "Poisson solver options (only used when `scf` is true)."
    doc_sgf_solver = ("Self-energy solver: 'Sancho-Rubio' (default), 'Lopez-Sancho', "
                      "'GEP', or 'Boundary-Schur'.")
    doc_espacing = "Energy grid spacing in `unit`. Required."
    doc_emin = "Lower bound of the energy grid in `unit`. Required."
    doc_emax = "Upper bound of the energy grid in `unit`. Required."
    doc_e_fermi = "Device Fermi level in `unit`. Required."
    doc_eta_lead = "Small imaginary broadening added to the lead energy. Default: 1e-5."
    doc_eta_device = "Small imaginary broadening added to the device energy. Default: 0."
    doc_out_dos = "Whether to write density of states. Default: False."
    doc_out_tc = "Whether to write transmission coefficient. Default: False."
    doc_out_current = "Whether to write self-consistent current. Default: False."
    doc_out_current_nscf = "Whether to write non-self-consistent current. Default: False."
    doc_out_ldos = "Whether to write local density of states. Default: False."
    doc_out_density = "Whether to write electron density. Default: False."
    doc_out_lcurrent = "Whether to write local current. Default: False."
    doc_density_options = "Density integration options (Ozaki or Fiori method)."
    doc_out_potential = "Whether to write the self-consistent electrostatic potential. Default: False."

    return [
        Argument("scf", bool, optional=True, default=False, doc=doc_scf),
        Argument("block_tridiagonal", bool, optional=True, default=False, doc=doc_block_tridiagonal),
        Argument("ele_T", [float, int], optional=False, doc=doc_ele_T),
        Argument("unit", str, optional=True, default="Hartree", doc=doc_unit),
        Argument("scf_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[scf_options()], doc=doc_scf_options),
        Argument("stru_options", dict, optional=False, sub_fields=stru_options(), doc=doc_stru_options),
        Argument("poisson_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[poisson_options()], doc=doc_poisson_options),
        Argument("sgf_solver", str, optional=True, default="Sancho-Rubio", doc=doc_sgf_solver),
        Argument("espacing", [int, float], optional=False, doc=doc_espacing),
        Argument("emin", [int, float], optional=False, doc=doc_emin),
        Argument("emax", [int, float], optional=False, doc=doc_emax),
        Argument("e_fermi", [int, float], optional=False, doc=doc_e_fermi),
        Argument("density_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[density_options()], doc=doc_density_options),
        Argument("eta_lead", [int, float], optional=True, default=1e-5, doc=doc_eta_lead),
        Argument("eta_device", [int, float], optional=True, default=0., doc=doc_eta_device),
        Argument("out_dos", bool, optional=True, default=False, doc=doc_out_dos),
        Argument("out_tc", bool, optional=True, default=False, doc=doc_out_tc),
        Argument("out_density", bool, optional=True, default=False, doc=doc_out_density),
        Argument("out_potential", bool, optional=True, default=False, doc=doc_out_potential),
        Argument("out_current", bool, optional=True, default=False, doc=doc_out_current),
        Argument("out_current_nscf", bool, optional=True, default=False, doc=doc_out_current_nscf),
        Argument("out_ldos", bool, optional=True, default=False, doc=doc_out_ldos),
        Argument("out_lcurrent", bool, optional=True, default=False, doc=doc_out_lcurrent)
    ]



def energy_grid_options():
    return Variant("method", [
        Argument("uniform", dict, [
            Argument("emin", [int, float], optional=False, doc="Lower energy relative to E_ref."),
            Argument("emax", [int, float], optional=False, doc="Upper energy relative to E_ref."),
            Argument("num_points", [int, None], optional=True, default=None,
                     doc="Number of nodes including endpoints; mutually exclusive with espacing."),
            Argument("espacing", [int, float, None], optional=True, default=None,
                     doc="Legacy parameter: point count is int((emax-emin)/espacing), including endpoints."),
        ]),
        Argument("clenshaw_curtis", dict, [
            Argument("num_points", int, optional=True, default=33,
                     doc="Odd node count >=3 per target. 17/33/65 nodes are nested at fixed temperature and window."),
            Argument("half_width", [int, float], optional=True, default=0.4,
                     doc="Half window in eV about each mu. Tails are not extrapolated or renormalized."),
        ]),
        Argument("direct", dict, [
            Argument("energies", list, optional=False, alias=["enerigies"],
                     doc="Nonempty list of finite energies relative to E_ref in unit. "
                         "Duplicate values are removed, preserving first occurrence order. "
                         "Distinct values must not collide at 8 decimal places. "
                         "Conductance requires at least two strictly increasing points."),
        ]),
    ], optional=True, default_tag="uniform")


def conductance_options():
    return [
        Argument("mu", list, optional=True, default=["Ef"],
                 doc="Nonempty list of Ef/Ev/Ec or numeric eV relative to E_ref. Does not change Hamiltonian or occupancy."),
        Argument("lead", str, optional=True, default="lead_L",
                 doc="lead_L or lead_R for Ef/Ev/Ec. Band edges are calculated automatically when requested."),
        Argument("spin_degeneracy", [int, None], optional=True, default=None,
                 doc="1 for explicit spin, 2 for spin-degenerate transmission. None uses model SOC convention."),
    ]


def validate_energy_options(task):
    """Cross-field validation shared by normalized JSON and the Python API."""
    import numpy as np
    from dpnegf.utils.energy_grid import uniform_nodes, clenshaw_curtis_nodes, direct_nodes, trapezoid_weights

    grid = task["energy_grid"]
    method = grid.get("method", "uniform")
    conductance = task.get("output_options", {}).get("conductance", False)
    if method == "uniform":
        uniform_nodes(grid)
    elif method == "direct":
        energies = direct_nodes(grid)
        if conductance:
            trapezoid_weights(energies)
        grid["energies"] = energies.tolist()
        grid.pop("enerigies", None)
    elif method == "clenshaw_curtis":
        clenshaw_curtis_nodes(grid.get("num_points", 33), task["ele_T"], grid.get("half_width", 0.4))
    else:
        raise ValueError(f"Unknown energy-grid method: {method}")
    if conductance or method == "clenshaw_curtis":
        if task.get("unit", "Hartree") != "eV":
            raise ValueError("Conductance and Clenshaw-Curtis currently require unit='eV'")
        if task.get("scf", False):
            raise ValueError("Conductance and Clenshaw-Curtis currently require scf=false")
        if not np.isfinite(task["ele_T"]) or task["ele_T"] <= 0:
            raise ValueError("Conductance requires ele_T > 0")
        for lead in ("lead_L", "lead_R"):
            voltage = task["stru_options"][lead]["voltage"]
            if not np.isfinite(voltage) or abs(voltage) > 1e-12:
                raise ValueError("Conductance and Clenshaw-Curtis require zero lead voltages")
        opts = task.get("conductance_options") or {}
        mu = opts.get("mu", ["Ef"])
        if not isinstance(mu, list) or not mu:
            raise ValueError("conductance_options.mu must be a nonempty list")
        for center in mu:
            if isinstance(center, str):
                if center not in ("Ef", "Ev", "Ec"):
                    raise ValueError("mu labels must be Ef, Ev or Ec")
            elif isinstance(center, bool) or not isinstance(center, (int, float)) or not np.isfinite(center):
                raise ValueError("numeric mu must be a finite energy in eV")
        if opts.get("lead", "lead_L") not in ("lead_L", "lead_R"):
            raise ValueError("conductance_options.lead must be lead_L or lead_R")
        if opts.get("spin_degeneracy") not in (None, 1, 2):
            raise ValueError("spin_degeneracy must be 1 or 2")
        if any(center in ("Ev", "Ec") for center in mu):
            task["stru_options"]["compute_band_edges"] = True
    if method == "clenshaw_curtis":
        outputs = task.get("output_options", {})
        if any(outputs.get(key, False) for key in ("density", "potential", "current", "current_nscf", "lcurrent")):
            raise ValueError("Clenshaw-Curtis is a transmission grid, not a density or finite-bias current grid")

def negf():
    doc_scf = "Whether to run a self-consistent (Poisson-NEGF) loop. Default: False (non-self-consistent transport)."
    doc_block_tridiagonal = ("Whether to block-tridiagonalize the device Hamiltonian for "
                             "faster recursive Green's function inversion. Default: False.")
    doc_ele_T = "Electronic temperature in Kelvin. Required."
    doc_unit = "Energy unit used for the energy grid and outputs. Choose 'Hartree' (default) or 'eV'."
    doc_scf_options = "SCF mixing options (only used when `scf` is true)."
    doc_stru_options = "Structure partition and k-mesh options: device region, left/right leads, PBC, k-mesh."
    doc_poisson_options = "Poisson solver options (only used when `scf` is true)."
    doc_espacing = "Energy grid spacing in `unit`. Required."
    doc_emin = "Lower bound of the energy grid in `unit`. Required."
    doc_emax = "Upper bound of the energy grid in `unit`. Required."
    doc_e_fermi = ("Device Fermi level in `unit`. Optional; if None, computed from the "
                   "lead Fermi level and applied to the device.")
    doc_eta_lead = "Small imaginary broadening added to the lead energy. Default: 1e-5."
    doc_eta_device = "Small imaginary broadening added to the device energy. Default: 0."

    doc_self_energy_options = ("Self-energy stage options: SGF solver (including the "
                               "contact-projected Boundary-Schur method), numba JIT, "
                               "on-disk cache, and CPU parallelism (joblib workers, "
                               "BLAS threads, ek batching).")
    doc_rgf_options = ("Recursive Green's function stage options: compute device "
                       "('cpu' or 'cuda[:index]'), optional CPU workers or multiple "
                       "CUDA devices, energy-loop chunk size, and worker deadlines. "
                       "Independent from the self-energy pool, which always runs on CPU.")
    doc_hs_cache = "On-disk cache of the device Hamiltonian and overlap matrix."
    doc_density_options = ""
    doc_output_options = "Which physical quantities to write out at the end of the run."

    return [
        Argument("scf", bool, optional=True, default=False, doc=doc_scf),
        Argument("block_tridiagonal", bool, optional=True, default=False, doc=doc_block_tridiagonal),
        Argument("plot_blocks", bool, optional=True, default=False, doc="Whether to plot the block tridiagonalization process"),
        Argument("ele_T", [float, int], optional=False, doc=doc_ele_T),
        Argument("unit", str, optional=True, default="Hartree", doc=doc_unit),
        Argument("hs_cache", dict, optional=True, default={}, sub_fields=hs_cache_options(), doc=doc_hs_cache),
        Argument("btd_initialization", str, optional=True, default="dense", doc="Whether to initialize the block-tridiagonalization with a dense or direct method. Default: 'dense'."),
        Argument("direct_btd_max_mib", [float, int, None], optional=True, default=None, doc="Maximum memory in MiB for direct BTD initialization. If None, no limit is applied."),
        Argument("scf_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[scf_options()], doc=doc_scf_options),
        Argument("stru_options", dict, optional=False, sub_fields=stru_options(), doc=doc_stru_options),
        Argument("poisson_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[poisson_options()], doc=doc_poisson_options),
        Argument("self_energy_options", dict, optional=True, default={}, sub_fields=self_energy_options(), doc=doc_self_energy_options),
        Argument("energy_grid", dict, optional=True, default={}, sub_fields=[], sub_variants=[energy_grid_options()], 
                 doc="Fixed transmission grid. Legacy emin/emax/espacing migrate to uniform. "
                     "Direct uses explicit energies in unit relative to E_ref. CC uses eV relative to E_ref."),
        Argument("conductance_options", dict, optional=True, default={}, 
                 sub_fields=conductance_options(), doc="Finite-temperature Landauer integration targets"),
        Argument("rgf_options", dict, optional=True, default={}, sub_fields=rgf_options_group(), doc=doc_rgf_options),
        Argument("e_fermi", [int, float], optional=True, default=None ,doc=doc_e_fermi),
        Argument("density_options", dict, optional=True, default={}, sub_fields=[], sub_variants=[density_options()], doc=doc_density_options),
        Argument("eta_lead", [int, float], optional=True, default=1e-5, doc=doc_eta_lead),
        Argument("eta_device", [int, float], optional=True, default=0., doc=doc_eta_device),
        Argument("trans_eigs_options", dict, optional=True, default={}, sub_fields=[
            Argument("incoming", str, optional=True, default="left",
                     doc="Incident lead: 'left' (default) or 'right'. Sets the propagation direction for both eigenvalues and channels."),
            Argument("n_channels", [int, None], optional=True, default=None,
                     doc=("Number of channels whose complex LCAO coefficients are reconstructed and saved, "
                          "selected by descending transmission eigenvalue. Must be nonnegative; 0 returns "
                          "coefficient tensors with zero channel columns, None (default) selects all thin-SVD channels, and values exceeding "
                          "the available count select all. Does not truncate tau_all or the total transmission; "
                          "tau_selected contains the selected values. Mutually exclusive with channel_indices "
                          "when both are non-null. Ignored when only trans_eigvals is enabled.")),
            Argument("channel_indices", [list, None], optional=True, default=None,
                     doc=("Unique nonnegative integer indices into the descending thin-SVD transmission "
                          "spectrum, starting at zero; e.g. [0, 2] reconstructs the first and third channels "
                          "in that order. Indices must be within the available spectrum at every energy/k point. "
                          "None (default) selects all channels unless n_channels is set; [] selects none. "
                          "Mutually exclusive with a non-null n_channels. Does not truncate tau_all; "
                          "ignored when only trans_eigvals is enabled.")),
            Argument("return_format", str, optional=True, default="original",
                     doc=("Channel coefficient layout: 'original' (default) returns a complex tensor "
                          "[device orbitals, selected channels] in original input device orbital order; "
                          "'blocks' returns a list of tensors in actual H/S block order. Original order "
                          "requires a validated orbital mapping from the loaded H/S cache; if mapping is "
                          "unknown, use 'blocks' or regenerate the cache. Ignored for eigenvalues-only output.")),
            Argument("psd_atol", [float, int], optional=True, default=0.,
                     doc=("Finite nonnegative absolute tolerance for Hermitian/positive-semidefinite checks "
                          "of each contact broadening Gamma=i(Sigma-Sigma^dagger), in Gamma's energy unit. "
                          "Default: 0. Hermitian residual tolerance is psd_atol + psd_rtol*||Gamma||_F; "
                          "negative eigenvalues below -max(psd_atol, psd_rtol*max(abs(eig(Gamma)))) raise an error. "
                          "This is independent of the positive-eigenvalue rank cutoff.")),
            Argument("psd_rtol", [float, int, None], optional=True, default=None,
                     doc=("Finite nonnegative dimensionless relative tolerance for the contact broadening "
                          "Hermitian/PSD checks, combined with psd_atol. None (default) uses 100*n*eps, "
                          "where n=max(1, contact dimension) and eps is machine precision of the real dtype.")),
            Argument("rank_atol", [float, int], optional=True, default=0.,
                     doc=("Finite nonnegative absolute rank cutoff for the contact broadening, in Gamma's "
                          "energy unit. Retain only eigenvalues strictly greater than "
                          "max(rank_atol, rank_rtol*largest_nonnegative_eigenvalue). Default: 0. "
                          "Affects both eigenvalues and channels. Discarding weak contact directions can "
                          "change transmission at narrow resonances; discarded broadening is not a "
                          "transmission error bound.")),
            Argument("rank_rtol", [float, int, None], optional=True, default=None,
                     doc=("Finite nonnegative dimensionless relative rank cutoff for the contact broadening, "
                          "combined with rank_atol. None (default) uses n*eps, where n=max(1, contact dimension) "
                          "and eps is machine precision of the real dtype. This contact-rank cutoff is not "
                          "a cutoff on transmission eigenvalues.")),
        ], doc=("Transmission eigenvalue/channel options, used when output_options.trans_eigvals or "
                "output_options.trans_eigchannel is true; either output automatically enables full RGF. "
                "Each energy/k point is decomposed independently. Channel selection only controls coefficient "
                "reconstruction and tau_selected; tau_all retains the full explicit thin-SVD spectrum, "
                "without implicit zero input directions. Degenerate channels may undergo unitary rotations.")),
        Argument("output_options", dict, optional=True, default={}, sub_fields=output_options(), doc=doc_output_options),
    ]


def output_options():
    return [
        Argument("dos", bool, optional=True, default=False, doc="Write density of states."),
        Argument("tc", bool, optional=True, default=False, doc="Write transmission coefficient."),
        Argument("trans_eigvals", bool, optional=True, default=False,
                 doc=("Write per-k/energy transmission eigenvalues to negf.out.pth; automatically enables "
                      "full RGF. Does not reconstruct channel coefficients. Controlled by trans_eigs_options "
                      "direction and contact thresholds; channel selection does not truncate the spectrum. Default: False.")),
        Argument("trans_eigchannel", bool, optional=True, default=False,
                 doc=("Write spectral-normalized complex LCAO transmission channels using full RGF, "
                      "automatically enabled for this output. Each energy's coefficients are transferred to CPU "
                      "and saved separately under trans_eigchannel/kXXXXXX/eXXXXXXXX.pth before proceeding; "
                      "negf.out.pth contains file indices. Each channel record also includes the full "
                      "eigenvalue spectrum and signed mulliken_weights [device atoms, selected channels] "
                      "in original atom order (None for unknown mappings). Selection and coefficient "
                      "layout follow trans_eigs_options. Default: False.")),
        Argument("conductance", bool, optional=True, default=False, 
                 doc="Write zero-bias non-SCF conductance; requires unit=eV and ele_T>0."),
        Argument("density", bool, optional=True, default=False, doc="Write electron density."),
        Argument("potential", bool, optional=True, default=False, doc="Write electrostatic potential."),
        Argument("current", bool, optional=True, default=False, doc="Write self-consistent current."),
        Argument("current_nscf", bool, optional=True, default=False, doc="Write non-self-consistent current."),
        Argument("ldos", bool, optional=True, default=False, doc="Write local density of states."),
        Argument("lcurrent", bool, optional=True, default=False, doc="Write local current."),
    ]


def self_energy_cache_options():
    return [
        Argument("use_saved", bool, optional=True, default=False,
                 doc="Whether to load self-energy from an on-disk HDF5 cache instead of recomputing."),
        Argument("save_path", [str, None], optional=True, default=None,
                 doc="Directory that holds (or will hold) the self-energy HDF5 files. "
                     "If None, defaults to `<results_path>/self_energy`."),
    ]


def self_energy_parallel_options():
    doc_n_workers = ("Number of joblib workers used to parallelize the self-energy "
                     "sweep over (k, E). -1 (default) or None auto-selects an upper "
                     "limit based on CPU and available memory. Each batch uses "
                     "active_workers=min(limit, batch task count). Must be a nonzero "
                     "integer or None; other negative integers follow joblib's "
                     "CPU-relative convention.")
    doc_cpu_budget = ("Total CPU cores the self-energy pool is allowed to size against. "
                      "Must be a positive integer or None. None (default) uses "
                      "os.cpu_count(), falling back to 1 if unavailable or invalid. "
                      "Per-batch BLAS threads are bounded by "
                      "max(1, cpu_budget // active_workers), including tail batches.")
    doc_blas_threads = ("BLAS/LAPACK threads per worker inside the Lopez-Sancho loop. "
                       "A positive integer skips probing and is clamped to the current "
                       "batch's per-worker CPU budget. None (default) skips SGF probes "
                       "when tasks <= 2 * active_workers: use up to 4 budgeted threads "
                       "if either principal layer has >=256 orbitals, otherwise 1. "
                       "These are conservative starting values, not hardware optima. "
                       "Longer batches time a parent-process sample at candidates "
                       "1, 2, 4, 8 and the per-worker budget, keeping only candidates "
                       "within budget. The 90s stopping check is between candidates, "
                       "not a hard timeout. Choices are cached by active worker count "
                       "only within this sweep; this is not a concurrent throughput benchmark.")
    doc_ek_batch = ("Batch size for (k, E) tasks handed to joblib. Larger = fewer "
                    "batches, more memory. Must be a positive integer, default 200. "
                    "Limits actual concurrency; smaller tail batches receive a "
                    "new BLAS budget when their active worker count changes.")
    return [
        Argument("n_workers", [int, None], optional=True, default=-1, doc=doc_n_workers),
        Argument("cpu_budget", [int, None], optional=True, default=None, doc=doc_cpu_budget),
        Argument("blas_threads", [int, None], optional=True, default=None, doc=doc_blas_threads),
        Argument("ek_batch_size", int, optional=True, default=200, doc=doc_ek_batch),
    ]


def self_energy_options():
    doc_solver = ("Self-energy solver: 'Sancho-Rubio' (default), 'Lopez-Sancho', "
                  "'GEP', or 'Boundary-Schur'. The first three return the full "
                  "principal-layer surface Green's function; Boundary-Schur "
                  "computes a contact-projected self-energy with Sancho fallback.")
    doc_numba_jit = ("Whether to JIT-compile the surface Green's function core with "
                     "numba. None (default) uses numba when available.")
    doc_info_display = ("Whether to log per-(k, E) self-energy solver info. Verbose; "
                        "off by default.")
    doc_cache = "On-disk cache of the self-energy for reuse across runs."
    doc_parallel = "CPU parallelism knobs for the self-energy sweep."
    return [
        Argument("solver", str, optional=True, default="Sancho-Rubio", doc=doc_solver),
        Argument("numba_jit", [bool, None], optional=True, default=None, doc=doc_numba_jit),
        Argument("info_display", bool, optional=True, default=False, doc=doc_info_display),
        Argument("cache", dict, optional=True, default={}, sub_fields=self_energy_cache_options(), doc=doc_cache),
        Argument("parallel", dict, optional=True, default={}, sub_fields=self_energy_parallel_options(), doc=doc_parallel),
    ]


def rgf_options_group():
    doc_device = ("Device used only for the RGF (recursive Green's function) step. "
                  "'cpu' (default) or 'cuda[:index]'. 'cuda' uses the current CUDA "
                  "device (normally logical cuda:0, subject to CUDA_VISIBLE_DEVICES). "
                  "Model construction and Hamiltonian initialization use the top-level "
                  "device option independently. Overridden by devices when supplied. "
                  "Self-energy always runs on CPU "
                  "because it goes through joblib + numba.")
    doc_devices = ("Optional list of explicit logical CUDA devices, e.g. "
                   "['cuda:0', 'cuda:1']. Overrides device. With multiple devices, "
                   "non-SCF energy batches run in one independent spawn process per GPU, "
                   "with a model-independent cache solver. The worker pool is reused "
                   "across k points and all workers are terminated on failure. "
                   "One batch runs per GPU and results retain energy-grid order. Each GPU holds its own "
                   "H/S blocks. Only the energy-grid RGF sweep is distributed; "
                   "density and local-current integrals use the first device. "
                   "Multiple devices require scf=false. Indices follow CUDA_VISIBLE_DEVICES.")
    doc_e_batch = ("Number of energy points solved in one batched RGF call. None "
                   "(default) auto-picks from free CUDA memory on 'cuda'; on a "
                   "single CPU it uses the full grid. In multi-GPU mode it is the "
                   "batch size per GPU. Multiple CPU workers require batch size 1; "
                   "null resolves to 1 in that mode.")
    doc_cpu_workers = ("Number of CPU worker processes for the non-SCF RGF energy sweep. "
                       "Default 1 runs in the main process; values above 1 use spawn "
                       "workers and require e_batch_size=1 or null.")
    doc_cpu_threads = ("Torch and BLAS/OpenMP threads per CPU RGF worker. Null leaves the "
                       "single-process caller unchanged and uses one thread per spawned "
                       "CPU worker.")
    doc_timeout = "Positive finite worker deadline in seconds, or null to disable it."
    doc_pending = ("Maximum number of in-flight plus completed-but-not-yet-merged energy "
                   "batches. Null defaults to twice the worker count.")
    return [
        Argument("device", str, optional=True, default="cpu", doc=doc_device),
        Argument("devices", [list, None], optional=True, default=None, doc=doc_devices),
        Argument("e_batch_size", [int, float, None], optional=True, default=None, doc=doc_e_batch),
        Argument("cpu_workers", int, optional=True, default=1, doc=doc_cpu_workers),
        Argument("cpu_threads", [int, None], optional=True, default=None, doc=doc_cpu_threads),
        Argument("startup_timeout", [int, float, None], optional=True, default=600.0, doc=doc_timeout),
        Argument("sync_timeout", [int, float, None], optional=True, default=600.0, doc=doc_timeout),
        Argument("task_timeout", [int, float, None], optional=True, default=3000.0, doc=doc_timeout),
        Argument("max_pending_results", [int, None], optional=True, default=None, doc=doc_pending),
    ]


def hs_cache_options():
    return [
        Argument("use_saved", bool, optional=True, default=False,
                 doc="Whether to load the device Hamiltonian and overlap from an on-disk cache."),
        Argument("save_path", [str, None], optional=True, default=None,
                 doc="Path to the saved Hamiltonian / overlap file. Required when use_saved is true."),
    ]

def stru_options():
    doc_kmesh = "K-mesh used for the device transverse Brillouin-zone sampling, [nkx, nky, nkz]. Default: [1, 1, 1]."
    doc_pbc = ("Periodic boundary condition applied to the device, list of three booleans "
               "for x/y/z. Default: [False, False, False].")
    doc_device = "Device region: atom index range and sorting."
    doc_lead_L = "Left lead: atom index range, voltage, k-mesh for lead Fermi-level, Bloch expansion."
    doc_lead_R = "Right lead: atom index range, voltage, k-mesh for lead Fermi-level, Bloch expansion."
    doc_gamma_center = "Whether the k-mesh is Gamma-centered. Default: True."
    doc_time_reversal_symmetry = "Whether to enforce time-reversal symmetry when folding the k-mesh. Default: True."
    doc_e_fermi_smearing = "Smearing method for lead Fermi-level determination. Default: 'FD' (Fermi-Dirac)."
    doc_eig_solver = "Eigenvalue solver used for lead Fermi-level calculation. Default: 'torch'."
    doc_nel_atom = "Number of valence electrons per element, e.g. {'C': 4}. Required for SCF or when computing lead Fermi-level."
    doc_compute_band_edges = "Whether to compute the conduction and valence band edges for each lead. Default: False."
    return [
        Argument("device", dict, optional=False, sub_fields=device(), doc=doc_device),
        Argument("lead_L", dict, optional=False, sub_fields=lead(), doc=doc_lead_L),
        Argument("lead_R", dict, optional=False, sub_fields=lead(), doc=doc_lead_R),
        Argument("kmesh", list, optional=True, default=[1,1,1], doc=doc_kmesh),
        Argument("pbc", list, optional=True, default=[False, False, False], doc=doc_pbc),
        Argument("gamma_center", list, optional=True, default=True, doc=doc_gamma_center),
        Argument("time_reversal_symmetry", list, optional=True, default=True, doc=doc_time_reversal_symmetry),
        Argument("e_fermi_smearing", str, optional=True, default="FD", doc=doc_e_fermi_smearing),
        Argument("eig_solver", str, optional=True, default="torch", doc=doc_eig_solver),
        Argument("compute_band_edges", bool, optional=True, default=False, doc=doc_compute_band_edges),
        Argument("nel_atom", [dict,None], optional=True, default=None, doc=doc_nel_atom)
    ]

def device():
    doc_id = "Atom index range of the device region, e.g. '32-64' (0-indexed, half-open)."
    doc_sort = "Whether to sort atoms in the device region along the transport axis. Default: True."

    return [
        Argument("id", str, optional=False, doc=doc_id),
        Argument("sort", bool, optional=True, default=True, doc=doc_sort)
    ]

def lead():
    doc_id = "Atom index range of the lead region, e.g. '0-32' (0-indexed, half-open)."
    doc_voltage = "Applied bias voltage on this lead, in `unit`. Required."
    doc_useBloch = "Whether to use Bloch expansion to reduce lead unit cell size. Default: False."
    doc_bloch_factor = "Bloch factor [nx, ny, nz] for the lead unit cell. Default: [1, 1, 1]."
    doc_kmesh_lead_Ef = "K-mesh used to compute the lead Fermi level, [nkx, nky, nkz]."
    doc_charge = "Doping charge on the lead, used when computing the lead Fermi level. Default: 0.0."
    return [
        Argument("id", str, optional=False, doc=doc_id),
        Argument("voltage", [int, float], optional=False, doc=doc_voltage),
        Argument("useBloch", bool, optional=True, default=False, doc=doc_useBloch),
        Argument("bloch_factor", list, optional=True, default=[1,1,1], doc=doc_bloch_factor),
        Argument("kmesh_lead_Ef", list, optional=True, doc=doc_kmesh_lead_Ef),
        Argument("charge", [int, float], optional=True, default=0.0, doc=doc_charge)
    ]

def scf_options():
    doc_mode = "SCF mixing algorithm. Currently only 'PDIIS' is supported."
    doc_PDIIS = "PDIIS (Periodic-DIIS) mixing parameters."

    return Variant("mode", [
        Argument("PDIIS", dict, PDIIS(), doc=doc_PDIIS)
        ], optional=True, default_tag="PDIIS", doc=doc_mode)

def PDIIS():
    doc_mixing_period = "How many iterations between DIIS extrapolations. Default: 3."
    doc_step_size = "Linear mixing step size between DIIS steps. Default: 0.05."
    doc_n_history = "Number of previous residuals kept for the DIIS subspace. Default: 6."
    doc_abs_err = "Absolute convergence tolerance on the SCF residual. Default: 1e-6."
    doc_rel_err = "Relative convergence tolerance on the SCF residual. Default: 1e-4."
    doc_max_iter = "Maximum SCF iterations. Default: 100."

    return [
        Argument("mixing_period", int, optional=True, default=3, doc=doc_mixing_period),
        Argument("step_size", [int, float], optional=True, default=0.05, doc=doc_step_size),
        Argument("n_history", int, optional=True, default=6, doc=doc_n_history),
        Argument("abs_err", [int, float], optional=True, default=1e-6, doc=doc_abs_err),
        Argument("rel_err", [int, float], optional=True, default=1e-4, doc=doc_rel_err),
        Argument("max_iter", int, optional=True, default=100, doc=doc_max_iter)
    ]

def poisson_options():
    doc_solver = ("Poisson solver backend. 'fmm' (default) uses the free-space Fast Multipole "
                  "Method; 'pyamg' uses an algebraic-multigrid finite-difference solver on a "
                  "grid; 'scipy' uses SciPy's sparse linear algebra on a grid.")
    doc_fmm = "FMM solver options."
    doc_pyamg = "pyamg (algebraic multigrid) solver options: grid, gates, dielectric and doped regions."
    doc_scipy = "SciPy sparse solver options: grid, gates, dielectric and doped regions."
    return Variant("solver", [
        Argument("fmm", dict, fmm(), doc=doc_fmm),
        Argument("pyamg", dict, pyamg(), doc=doc_pyamg),
        Argument("scipy", dict, scipy(), doc=doc_scipy)
    ], optional=True, default_tag="fmm", doc=doc_solver)

def density_options():
    doc_method = ("Density integration method. 'Ozaki' (default) uses the Ozaki contour with "
                  "Matsubara-pole expansion; 'Fiori' uses real-axis integration with Gauss "
                  "quadrature (used with the Fiori/effective-mass approach).")
    doc_Ozaki = "Ozaki-contour options."
    doc_Fiori = "Fiori real-axis integration options."
    return Variant("method", [
        Argument("Ozaki", dict, Ozaki(), doc=doc_Ozaki),
        Argument("Fiori", dict, Fiori(), doc=doc_Fiori)
    ], optional=True, default_tag="Ozaki", doc=doc_method)

def Ozaki():
    doc_M_cut = "Number of Ozaki poles kept. Default: 30."
    doc_R = "Radius of the semicircular contour in `unit`. Default: 1e6."
    doc_n_gauss = "Number of Gauss-Legendre points on the equilibrium contour. Default: 10."
    return [
        Argument("R", [int, float], optional=True, default=1e6, doc=doc_R),
        Argument("M_cut", int, optional=True, default=30, doc=doc_M_cut),
        Argument("n_gauss", int, optional=True, default=10, doc=doc_n_gauss),
    ]

def Fiori():
    doc_n_gauss = "Number of Gauss quadrature points along the real-axis integration. Default: 100."
    doc_integrate_way = "Integration strategy for the Fiori method: 'direct' or 'gauss'. Default: 'direct'."
    return [
        Argument("integrate_way", int, optional=True, default='direct', doc=doc_integrate_way),
        Argument("n_gauss", int, optional=True, default=100, doc=doc_n_gauss)
    ]

def fmm():
    doc_err = "Requested FMM accuracy on the Coulomb sum. Default: 1e-5."

    return [
        Argument("err", [int, float], optional=True, default=1e-5, doc=doc_err)
    ]

def pyamg():
    doc_err = "Error target passed to the AMG solver. Default: 1e-5."
    doc_tolerance = "Convergence tolerance of the AMG linear solve. Default: 1e-7."
    doc_grid = "Real-space grid used to discretize the Poisson equation."
    doc_gate = "Dirichlet boundary condition for a metallic gate (x/y/z range and applied voltage)."
    doc_dielectric = ("Rectangular region with a fixed relative permittivity. Additional regions "
                       "can be added via `dielectric_region2` ... `dielectric_region6`.")
    doc_doped = "Rectangular region with a fixed doping charge density."
    doc_max_iter = "Maximum AMG iterations. Default: 100."
    doc_mix_rate = "Underrelaxation between successive Poisson solves. Default: 0.25."
    doc_poisson_dtype = "Floating precision of the Poisson solver ('float32' or 'float64'). Default: 'float64'."
    return [
        Argument("err", [int, float], optional=True, default=1e-5, doc=doc_err),
        Argument("tolerance", [int, float], optional=True, default=1e-7, doc=doc_tolerance),
        Argument("max_iter", int, optional=True, default=100, doc=doc_max_iter),
        Argument("mix_rate", int, optional=True, default=0.25, doc=doc_mix_rate),
        Argument("poisson_dtype", str, optional=True, default='float64', doc=doc_poisson_dtype),
        Argument("grid", dict, optional=False, sub_fields=grid(), doc=doc_grid),
        Argument("gate_top", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_bottom", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_left", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_right", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("dielectric_region", dict, optional=False, sub_fields=dielectric(), doc=doc_dielectric),
        *[
            Argument(f"dielectric_region{i}", dict, optional=True, sub_fields=dielectric(), doc=doc_dielectric)
            for i in range(2, 7)
        ],
        Argument("doped_region", dict, optional=False, sub_fields=doped(), doc=doc_doped)
    ]

def scipy():
    doc_err = "Residual threshold on the potential update. Default: 1e-5."
    doc_tolerance = "Convergence tolerance of the sparse linear solve. Default: 1e-7."
    doc_grid = "Real-space grid used to discretize the Poisson equation."
    doc_gate = "Dirichlet boundary condition for a metallic gate (x/y/z range and applied voltage)."
    doc_dielectric = ("Rectangular region with a fixed relative permittivity. Additional regions "
                       "can be added via `dielectric_region2` ... `dielectric_region6`.")
    doc_doped = "Rectangular region with a fixed doping charge density."
    doc_max_iter = "Maximum Poisson iterations. Default: 100."
    doc_mix_rate = "Underrelaxation between successive Poisson solves. Default: 0.25."
    doc_poisson_dtype = "Floating precision of the Poisson solver ('float32' or 'float64'). Default: 'float64'."
    return [
        Argument("err", [int, float], optional=True, default=1e-5, doc=doc_err),
        Argument("tolerance", [int, float], optional=True, default=1e-7, doc=doc_tolerance),
        Argument("max_iter", int, optional=True, default=100, doc=doc_max_iter),
        Argument("mix_rate", int, optional=True, default=0.25, doc=doc_mix_rate),
        Argument("poisson_dtype", str, optional=True, default='float64', doc=doc_poisson_dtype),
        Argument("with_Dirichlet_leads", bool, optional=True, default=False, doc="Whether to use Dirichlet boundary condition for leads"),
        Argument("grid", dict, optional=True, sub_fields=grid(), doc=doc_grid),
        Argument("gate_top", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_bottom", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_left", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("gate_right", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("lead_L", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("lead_R", dict, optional=True, sub_fields=Dirichlet_BC(), doc=doc_gate),
        Argument("dielectric_region", dict, optional=True, sub_fields=dielectric(), doc=doc_dielectric),
        *[
            Argument(f"dielectric_region{i}", dict, optional=True, sub_fields=dielectric(), doc=doc_dielectric)
            for i in range(2, 7)
        ],
        Argument("doped_region1", dict, optional=True, sub_fields=doped(), doc=doc_doped),
        Argument("doped_region2", dict, optional=True, sub_fields=doped(), doc=doc_doped)
    ]

def grid():
    doc_xrange = "Grid range along x as 'start:stop:n' (Angstrom, n points)."
    doc_yrange = "Grid range along y as 'start:stop:n' (Angstrom, n points)."
    doc_zrange = "Grid range along z as 'start:stop:n' (Angstrom, n points)."
    return [
        Argument("x_range", str, optional=False, doc=doc_xrange),
        Argument("y_range", str, optional=False, doc=doc_yrange),
        Argument("z_range", str, optional=False, doc=doc_zrange),
    ]

def Dirichlet_BC():
    doc_xrange = "Range along x as 'x0:x1' (Angstrom)."
    doc_yrange = "Range along y as 'y0:y1' (Angstrom)."
    doc_zrange = "Range along z as 'z0:z1' (Angstrom)."
    doc_voltage = "Applied voltage on this Dirichlet boundary in `unit`. Default: None."
    return [
        Argument("x_range", str, optional=False, doc=doc_xrange),
        Argument("y_range", str, optional=False, doc=doc_yrange),
        Argument("z_range", str, optional=False, doc=doc_zrange),
        Argument("voltage", [int, float], optional=True, doc=doc_voltage, default=None)
    ]

def dielectric():
    doc_xrange = "Range along x as 'x0:x1' (Angstrom)."
    doc_yrange = "Range along y as 'y0:y1' (Angstrom)."
    doc_zrange = "Range along z as 'z0:z1' (Angstrom)."
    doc_permittivity = "Relative permittivity of the region."
    return [
        Argument("x_range", str, optional=False, doc=doc_xrange),
        Argument("y_range", str, optional=False, doc=doc_yrange),
        Argument("z_range", str, optional=False, doc=doc_zrange),
        Argument("relative permittivity", [int, float], optional=False, doc=doc_permittivity)
    ]

def doped():
    doc_xrange = "Range along x as 'x0:x1' (Angstrom)."
    doc_yrange = "Range along y as 'y0:y1' (Angstrom)."
    doc_zrange = "Range along z as 'z0:z1' (Angstrom)."
    doc_charge = "Fixed doping charge (electrons per unit cell of the region)."
    return [
        Argument("x_range", str, optional=False, doc=doc_xrange),
        Argument("y_range", str, optional=False, doc=doc_yrange),
        Argument("z_range", str, optional=False, doc=doc_zrange),
        Argument("charge", [int, float], optional=False, doc=doc_charge)
    ]

def run_options():
    doc_task = "Which electronic-structure or transport task to run and its detailed options. See `task_options` below."
    doc_structure = "Path to the structure file (xyz/vasp/etc.). The CLI `--structure` flag takes precedence when provided."
    doc_gui = "Whether to launch the GUI. Default: False."
    doc_device = ("The torch device for model construction, Hamiltonian initialization and "
                  "lead electronic structure. Choose 'cpu' or 'cuda[:int]'. "
                  "Default: None (use the device stored in the model ckpt). "
                  "RGF uses rgf_options.device or rgf_options.devices.")
    doc_dtype = ("DeePTB model precision ('float32' or 'float64'). If omitted, the checkpoint "
                 "determines the precision. NEGF uses float64 energies and complex128 "
                 "Green's functions for either model precision. cal_bandgap requires float32.")
    doc_pbc = ("Overall periodic boundary condition of the input structure. "
                 "Bool applies to all three axes; a list of three bools sets x/y/z individually. "
                 "Default: None (inferred from the structure file).")

    args = [
        Argument("task_options", dict, sub_fields=[], optional=True, sub_variants=[task_options()], doc = doc_task),
        Argument("structure", [str,None], optional=True, default=None, doc = doc_structure),
        Argument("output", str, optional=True,
                 doc="Output directory relative to the working directory. CLI -o takes precedence."),
        Argument("pbc", [None, bool, list], optional=True, doc=doc_pbc, default=None),
        Argument("use_gui", bool, optional=True, default=False, doc = doc_gui),
        Argument("device", [str,None], optional = True, default=None, doc = doc_device),
        Argument("dtype", [str,None], optional = True, default=None, doc = doc_dtype),
        AtomicData_options_sub()
    ]

    return Argument("run_op", dict, args)

def normalize_run(data):

    _migrate_legacy_negf_task_options(data)

    run_op = run_options()
    data = run_op.normalize_value(data)
    run_op.check_value(data, strict=True)
    if "output" in data and not data["output"].strip():
        raise ValueError("output must be a nonempty directory path")

    if data.get("task_options", {}).get("task") == "negf":
        from dpnegf.utils.parrallel import validate_rgf_options
        from dpnegf.negf.surface_green import validate_self_energy_method

        validate_energy_options(data["task_options"])
        task = data["task_options"]
        self_energy_options = task.get("self_energy_options") or {}
        validate_self_energy_method(self_energy_options.get("solver", "Sancho-Rubio"))
        rgf_options = task["rgf_options"]
        validated_rgf = validate_rgf_options(rgf_options, scf=task["scf"])
        if validated_rgf["cpu_workers"] > 1 and rgf_options.get("e_batch_size") is None:
            rgf_options["e_batch_size"] = 1
        if task["btd_initialization"] not in ["dense", "direct"]:
            raise ValueError(f"Invalid btd_initialization: {task['btd_initialization']}. Must be 'dense' or 'direct'.")
        if task["btd_initialization"] == "direct":
            if not task["block_tridiagonal"] or task["plot_blocks"]:
                raise ValueError("btd_initialization='direct' requires block_tridiagonal=True and plot_blocks=False.")
            if any(
                value.get("useBloch", False)
                for key, value in task["stru_options"].items()
                if key.startswith("lead")
            ):
                raise ValueError("btd_initialization='direct' does not support Bloch expansion in leads.")
        if (
            task["direct_btd_max_mib"] is not None
            and task["direct_btd_max_mib"] <= 0):
            raise ValueError("direct_btd_max_mib must be positive.")
    elif data.get("task_options", {}).get("task") == "cal_bandgap":
        validate_cal_bandgap_options(data)
    return data


def validate_cal_bandgap_options(data):
    """Validate cross-field constraints for the standalone band-gap task."""
    import math

    from dpnegf.band.solver_utils import normalize_solver_options

    dtype = data.get("dtype")
    if dtype is not None and dtype != "float32":
        raise ValueError(
            "cal_bandgap supports float32 inference only; DeePTB checkpoints are trained in float32."
        )
    task = data["task_options"]
    defaults = {
        "structure_options": {"mode": "auto", "pbc": None, "periodic_length": None},
        "occupation_options": {"nel_atom": None, "charge": 0.0},
        "solver_options": {
            "method": "auto", "backend": "superlu", "dense_limit": 1000,
            "edge_tol": 1e-5, "energy_bounds": [-10.0, 10.0], "energy_shift": None,
        },
        "k_options": {"initial_nk": 9, "min_nk": 17, "max_nk": 65, "gap_tol": 0.01, "local_refine": False},
        "output_options": {
            "bands_per_side": 4, "all_bands": False, "plot": True,
            "plot_nk": 0, "plot_window": None, "effective_mass": False, "wavefunction": False,
        },
        "wavefunction_options": {
            "kpoints": ["VBM", "CBM"], "bands": ["VB", "CB"], "solver": "auto",
            "projection": "mulliken", "degeneracy_tol": 1e-5, "plot_degenerate_sum": True,
            "save_coefficients": True, "plot": True, "plot_types": ["atomic", "axial"],
        },
        "effective_mass_options": {
            "relative_tol": 0.05, "absolute_tol": 0.01, "position_tol": 1e-5,
            "initial_half_width": None, "max_refinements": 4,
            "sampling_strategy": "adaptive",
        },
        "cache_options": {
            "use_saved": True, "save": True, "path": None,
            "legacy_path": None, "mode": "normal",
            "reuse_spectra": True, "verify_band_edges": True,
        },
    }
    for group_name, fields in defaults.items():
        group = task.setdefault(group_name, {})
        for key, value in fields.items():
            group.setdefault(key, value)
    task["solver_options"] = normalize_solver_options(task["solver_options"])
    structure = task["structure_options"]
    occupation = task["occupation_options"]
    solver = task["solver_options"]
    k_options = task["k_options"]
    output = task["output_options"]
    effective_mass = task["effective_mass_options"]
    cache = task["cache_options"]
    if cache["mode"] not in ("normal", "effective_mass_only", "wavefunction_only"):
        raise ValueError("cache_options.mode must be normal, effective_mass_only or wavefunction_only.")
    if cache["mode"] == "wavefunction_only":
        if not cache["legacy_path"]:
            raise ValueError("cache_options.legacy_path is required in wavefunction_only mode.")
        if not cache["use_saved"]:
            raise ValueError("wavefunction_only requires cache_options.use_saved=true.")
        if output["effective_mass"]:
            raise ValueError("wavefunction_only cannot compute effective mass.")
        output["wavefunction"] = True
    if cache["mode"] == "effective_mass_only":
        if output["wavefunction"]:
            raise ValueError("Wavefunctions require normal or wavefunction_only cache mode.")
        if not cache["legacy_path"]:
            raise ValueError("cache_options.legacy_path is required in effective_mass_only mode.")
        if not output["effective_mass"]:
            raise ValueError("effective_mass_only mode requires output_options.effective_mass=true.")

    if structure["mode"] not in ("auto", "finite", "periodic"):
        raise ValueError("cal_bandgap.structure_options.mode must be auto, finite, or periodic.")
    task_pbc = structure["pbc"]
    if task_pbc is not None:
        if (
            not isinstance(task_pbc, list)
            or len(task_pbc) != 3
            or any(not isinstance(value, bool) for value in task_pbc)
        ):
            raise ValueError("cal_bandgap.structure_options.pbc must be null or a list of three booleans.")
        if sum(task_pbc) > 1:
            raise ValueError(
                "cal_bandgap currently supports only one-dimensional periodic boundary conditions; "
                "multi-axis structure_options.pbc will be implemented in a future release."
            )
        if structure["mode"] == "finite" and any(task_pbc):
            raise ValueError("mode='finite' conflicts with structure_options.pbc selecting a periodic axis.")
    length = structure["periodic_length"]
    if length is not None and (not math.isfinite(length) or length <= 0):
        raise ValueError("cal_bandgap.structure_options.periodic_length must be finite and positive.")

    pbc = data.get("pbc")
    if pbc is not None:
        if isinstance(pbc, bool):
            effective_pbc = [pbc] * 3
        elif isinstance(pbc, list) and len(pbc) == 3 and all(isinstance(x, bool) for x in pbc):
            effective_pbc = pbc
        else:
            raise ValueError("Top-level pbc must be a bool or a list of three booleans.")
        periodic_axes = [i for i, value in enumerate(effective_pbc) if value]
        if len(periodic_axes) > 1:
            raise ValueError(
                "cal_bandgap currently supports only one-dimensional periodic boundary conditions; "
                "multi-axis pbc will be implemented in a future release."
            )
        if structure["mode"] == "finite" and periodic_axes:
            raise ValueError("mode='finite' conflicts with periodic top-level pbc.")
        if (
            structure["mode"] == "periodic"
            and periodic_axes
            and task_pbc is not None
            and periodic_axes != [i for i, value in enumerate(task_pbc) if value]
        ):
            raise ValueError("mode='periodic' requires top-level pbc and structure_options.pbc to select the same axis.")
    if structure["mode"] == "finite" and length is not None:
        raise ValueError("periodic_length cannot be set with mode='finite'.")

    charge = occupation["charge"]
    if not math.isfinite(charge):
        raise ValueError("cal_bandgap.occupation_options.charge must be finite.")
    nel_atom = occupation["nel_atom"]
    if nel_atom is not None:
        if not nel_atom:
            raise ValueError("cal_bandgap.occupation_options.nel_atom cannot be empty.")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               or not math.isfinite(value) or value < 0 for value in nel_atom.values()):
            raise ValueError("nel_atom values must be finite, nonnegative electron counts.")

    if solver["method"] not in ("auto", "dense", "inertia", "shift-invert"):
        raise ValueError("solver_options.method must be auto, dense, inertia, or shift-invert.")
    if solver["backend"] not in ("superlu", "zhetrf"):
        raise ValueError("solver_options.backend must be 'superlu' or 'zhetrf'.")
    if solver["dense_limit"] < 1:
        raise ValueError("solver_options.dense_limit must be positive.")
    edge_tol = solver["edge_tol"]
    if not math.isfinite(edge_tol) or edge_tol <= 0:
        raise ValueError("solver_options.edge_tol must be finite and positive.")
    bounds = solver["energy_bounds"]
    if len(bounds) != 2 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in bounds) or bounds[0] >= bounds[1]:
        raise ValueError("solver_options.energy_bounds must be two finite, increasing energies.")
    shift = solver["energy_shift"]
    if shift is not None and not math.isfinite(shift):
        raise ValueError("solver_options.energy_shift must be finite when provided.")

    if k_options["initial_nk"] < 3:
        raise ValueError("k_options.initial_nk must be at least 3.")
    if k_options["min_nk"] < k_options["initial_nk"]:
        raise ValueError("k_options.min_nk must be at least initial_nk.")
    if k_options["max_nk"] < k_options["min_nk"]:
        raise ValueError("k_options.max_nk must be at least min_nk.")
    gap_tol = k_options["gap_tol"]
    if not math.isfinite(gap_tol) or gap_tol <= 2 * edge_tol:
        raise ValueError("k_options.gap_tol must be finite and greater than twice solver_options.edge_tol.")

    from dpnegf.band.wavefunction import validate_wavefunction_options

    validate_wavefunction_options(task["wavefunction_options"])
    if output["bands_per_side"] < 1:
        raise ValueError("output_options.bands_per_side must be positive.")
    if output["all_bands"] and solver["method"] not in ("auto", "dense"):
        raise ValueError("output_options.all_bands requires method='dense' or 'auto'.")
    if output["plot_nk"] not in (0,) and output["plot_nk"] < 2:
        raise ValueError("output_options.plot_nk must be 0 or at least 2.")
    plot_window = output["plot_window"]
    if plot_window is not None and (
        len(plot_window) != 2
        or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in plot_window)
        or plot_window[0] >= plot_window[1]
    ):
        raise ValueError("output_options.plot_window must be null or two finite, increasing energies.")

    for key in ("relative_tol", "absolute_tol", "position_tol"):
        value = effective_mass[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"effective_mass_options.{key} must be finite and positive.")
    if effective_mass["sampling_strategy"] not in ("nested", "adaptive", "five_point"):
        raise ValueError("effective_mass_options.sampling_strategy must be 'nested', 'adaptive', or 'five_point'.")
    half_width = effective_mass["initial_half_width"]
    if half_width is not None and (
        isinstance(half_width, bool) or not isinstance(half_width, (int, float))
        or not math.isfinite(half_width) or not 0 < half_width <= 0.5
    ):
        raise ValueError("effective_mass_options.initial_half_width must be null or in (0, 0.5].")
    if not isinstance(effective_mass["max_refinements"], int) or isinstance(effective_mass["max_refinements"], bool) \
            or effective_mass["max_refinements"] < 2:
        raise ValueError("effective_mass_options.max_refinements must be an integer of at least 2.")


# (flat legacy key)  -> tuple describing where it now lives inside task_options.
# Tuples of length 1 = top-level under task_options; length 2 = one sub-dict; etc.
_NEGF_LEGACY_KEY_MAP = {
    "emin":                  ("energy_grid", "emin"),
    "emax":                  ("energy_grid", "emax"),
    "espacing":              ("energy_grid", "espacing"),
    "sgf_solver":            ("self_energy_options", "solver"),
    "se_numba_jit":          ("self_energy_options", "numba_jit"),
    "se_info_display":       ("self_energy_options", "info_display"),
    "use_saved_se":          ("self_energy_options", "cache", "use_saved"),
    "self_energy_save_path": ("self_energy_options", "cache", "save_path"),
    "n_cpus":                ("self_energy_options", "parallel", "cpu_budget"),
    "rgf_device":            ("rgf_options", "device"),
    "e_batch_size":          ("rgf_options", "e_batch_size"),
    "use_saved_HS":          ("hs_cache", "use_saved"),
    "saved_HS_path":         ("hs_cache", "save_path"),
    "out_dos":               ("output_options", "dos"),
    "out_tc":                ("output_options", "tc"),
    "out_density":           ("output_options", "density"),
    "out_potential":         ("output_options", "potential"),
    "out_current":           ("output_options", "current"),
    "out_current_nscf":      ("output_options", "current_nscf"),
    "out_ldos":              ("output_options", "ldos"),
    "out_lcurrent":          ("output_options", "lcurrent"),
}


def _migrate_legacy_negf_task_options(data):
    """Rewrite pre-refactor flat NEGF keys into the new nested shape in place.

    The NEGF `task_options` block used to expose parallelism, RGF device,
    self-energy caching, and HS caching as top-level flat keys. They now live
    under `self_energy_options`, `rgf_options`, and `hs_cache`. To avoid
    breaking existing input files, this function inspects `task_options`
    before strict-schema check, and for each legacy key it finds:

      * emits `log.warning` naming the new location,
      * moves the value into the correct nested sub-dict (creating parents),
      * deletes the flat key so the strict check sees the new shape only.

    Only runs when `task_options.task == 'negf'`. Silent no-op otherwise.
    """
    if not isinstance(data, dict):
        return
    task_options = data.get("task_options")
    if not isinstance(task_options, dict):
        return
    if task_options.get("task") != "negf":
        return

    explicit_grid = "energy_grid" in task_options
    for legacy_key, path in _NEGF_LEGACY_KEY_MAP.items():
        if legacy_key not in task_options:
            continue
        value = task_options.pop(legacy_key)
        new_location = "task_options." + ".".join(path)
        log.warning(
            f"NEGF task_options: '{legacy_key}' is deprecated; "
            f"use '{new_location}' instead. "
            f"Migrating value automatically for this run."
        )

        if explicit_grid and legacy_key in ("emin", "emax", "espacing"):
            log.warning(
                f"NEGF task_options: both legacy '{legacy_key}' and "
                f"'energy_grid' are set; keeping the value from 'energy_grid'."
            )
            continue

        cursor = task_options
        for parent in path[:-1]:
            existing = cursor.get(parent)
            if not isinstance(existing, dict):
                existing = {}
                cursor[parent] = existing
            cursor = existing
        leaf = path[-1]
        if leaf in cursor:
            log.warning(
                f"NEGF task_options: both legacy '{legacy_key}' and "
                f"'{new_location}' are set; keeping the value from '{new_location}'."
            )
        else:
            cursor[leaf] = value

def task_options():
    doc_task = '''The string define the task to conduct:
                    - `negf`: for non-equilibrium green function calculation.
                    - `tbtrans_negf`: for non-equilibrium green function calculation with tbtrans.
                    - `cal_bandgap`: for finite HOMO-LUMO or one-dimensional periodic band-gap calculation.
                '''

    return Variant("task", [
            Argument("negf", dict, negf()),
            Argument("tbtrans_negf", dict, tbtrans_negf()),
            Argument("cal_bandgap", dict, cal_bandgap()),
        ],optional=False, doc=doc_task)


def cal_bandgap():
    """Options for the standalone electronic band-gap task."""
    return [
        Argument("structure_options", dict, optional=True, default={}, sub_fields=[
            Argument("mode", str, optional=True, default="auto",
                     doc="Structure mode: auto, finite, or one-dimensional periodic."),
            Argument("pbc", [list, None], optional=True, default=None,
                     doc="Periodic boundary flags [x, y, z] selecting the periodic axis (at most one True; multi-axis PBC is not supported yet)."),
            Argument("periodic_length", [float, int, None], optional=True, default=None,
                     doc="Optional replacement length in Angstrom for the periodic cell vector; coordinates are unchanged."),
        ]),
        Argument("occupation_options", dict, optional=True, default={}, sub_fields=[
            Argument("nel_atom", [dict, None], optional=True, default=None,
                     doc="Valence electron count per element. Defaults to the DPNEGF valence table."),
            Argument("charge", [float, int], optional=True, default=0.0,
                     doc="Positive charge removes electrons from the neutral structure."),
        ]),
        Argument("solver_options", dict, optional=True, default={}, sub_fields=[
            Argument("method", str, optional=True, default="auto",
                     doc="Spectrum solver: auto, dense, inertia, or shift-invert."),
            Argument("backend", str, optional=True, default="superlu",
                     doc=("Inertia-counting backend. Supported values are 'superlu' and 'zhetrf'. "
                          "'zhetrf' uses dense complex Hermitian Bunch-Kaufman factorization "
                          "subject to memory and dimension limits.")),
            Argument("dense_limit", int, optional=True, default=1000,
                     doc="Largest orbital dimension automatically sent to the dense solver."),
            Argument("edge_tol", [float, int], optional=True, default=1e-5,
                     doc="Energy bisection interval width in eV for inertia solving."),
            Argument("energy_bounds", list, optional=True, default=[-10.0, 10.0],
                     doc="Initial energy interval in eV for inertia solving; it expands when needed."),
            Argument("energy_shift", [float, int, None], optional=True, default=None,
                     doc="Optional shift-invert energy hint in eV."),
            Argument("zhetrf_max_n", int, optional=True, default=3000,
                     doc="Maximum matrix dimension allowed for the dense Hermitian ZHETRF inertia backend."),
            Argument("zhetrf_max_workspace_mib", int, optional=True, default=512,
                     doc="Estimated temporary memory budget in MiB for ZHETRF inertia factorization."),
            Argument("shift_hint_policy", str, optional=True, default="midgap",
                     doc="Warm-start shift selection policy: midgap or gap_window."),
            Argument("bloch_assembly", str, optional=True, default="direct",
                     doc="Sparse Bloch matrix assembly strategy: direct or grouped."),
        ]),
        Argument("k_options", dict, optional=True, default={}, sub_fields=[
            Argument("initial_nk", int, optional=True, default=9,
                     doc="Initial nested one-dimensional half-BZ grid size (at least 3)."),
            Argument("min_nk", int, optional=True, default=17,
                     doc="Convergence is only accepted on grids of at least this size, avoiding premature convergence on coarse grids."),
            Argument("max_nk", int, optional=True, default=65,
                     doc="Maximum nested grid size."),
            Argument("gap_tol", [float, int], optional=True, default=0.01,
                     doc="Requested adjacent-grid band-edge stability in eV."),
            Argument("local_refine", bool, optional=True, default=False,
                     doc="Refine sampled local VBM and CBM extrema using additional real k-point evaluations."),
        ]),
        Argument("output_options", dict, optional=True, default={}, sub_fields=[
            Argument("bands_per_side", int, optional=True, default=4,
                     doc="Number of ordered bands to retain on each side of the occupation edge."),
            Argument("all_bands", bool, optional=True, default=False,
                     doc="Retain the complete spectrum. Only available with the dense solver."),
            Argument("plot", bool, optional=True, default=True,
                     doc="Write band-edge and band-structure plots when an output directory is available."),
            Argument("plot_nk", int, optional=True, default=0,
                     doc="Additional evenly spaced k points to evaluate for plotting (0 disables them)."),
            Argument("plot_window", [list, None], optional=True, default=None,
                     doc="Optional [minimum, maximum] energy window in eV relative to the plotted reference."),
            Argument("effective_mass", bool, optional=True, default=False,
                     doc="Compute directional electron and hole effective masses after bandgap convergence."),
            Argument("wavefunction", bool, optional=True, default=False,
                     doc="Compute selected eigenstates and atom-resolved Mulliken weights."),
        ]),
        Argument("wavefunction_options", dict, optional=True, default={}, sub_fields=[
            Argument("kpoints", list, optional=True, default=["VBM", "CBM"],
                     doc="Fractional triples or VBM, CBM, GAMMA, ZONE_BOUNDARY."),
            Argument("bands", list, optional=True, default=["VB", "CB"],
                     doc="One-based band indices or edge-relative labels such as VB-1 and CB+1."),
            Argument("solver", str, optional=True, default="auto",
                     doc="Wavefunction solver: auto, dense or shift-invert."),
            Argument("projection", str, optional=True, default="mulliken",
                     doc="Atom-resolved projection, currently mulliken."),
            Argument("degeneracy_tol", [float, int], optional=True, default=1e-5,
                     doc="Maximum adjacent energy spacing in eV within a degenerate group."),
            Argument("plot_degenerate_sum", bool, optional=True, default=True,
                     doc="Include summed weights for complete degenerate groups."),
            Argument("save_coefficients", bool, optional=True, default=True,
                     doc="Include complex eigenvectors in eigenstates.npz."),
            Argument("plot", bool, optional=True, default=True,
                     doc="Render wavefunction plots independently of the band plot switch."),
            Argument("plot_types", list, optional=True, default=["atomic", "axial"],
                     doc="Plot atomic weights and/or layer sums along the periodic axis."),
        ]),
        Argument("effective_mass_options", dict, optional=True, default={}, sub_fields=[
            Argument("relative_tol", [float, int], optional=True, default=0.05,
                     doc="Relative tolerance for adjacent local-grid and fitting-window effective masses."),
            Argument("absolute_tol", [float, int], optional=True, default=0.01,
                     doc="Absolute effective-mass tolerance in units of the free-electron mass."),
            Argument("position_tol", [float, int], optional=True, default=1e-5,
                     doc="Fractional axial tolerance for band-edge refinement and five-point stationary-position validation."),
            Argument("initial_half_width", [float, int, None], optional=True, default=None,
                     doc="Initial fractional local half-width (an upper bound for five_point); null selects it from the converged k grid."),
            Argument("max_refinements", int, optional=True, default=4,
                     doc="Maximum refinement level: density per nested window, or same-center halvings after the initial five-point template (at least 2)."),
            Argument("sampling_strategy", str, optional=True, default="adaptive",
                     doc="Local sampling algorithm: nested uses 5/9/17 grids; adaptive reuses nonuniform samples; five_point uses Richardson-extrapolated five-point derivatives, stationary-edge validation, and same-center step halving."),
        ]),
        Argument("cache_options", dict, optional=True, default={}, sub_fields=[
            Argument("use_saved", bool, optional=True, default=True,
                     doc="Load a matching real-space H/S block cache when available."),
            Argument("save", bool, optional=True, default=True,
                     doc="Save inferred real-space H/S blocks for reuse."),
            Argument("path", [str, None], optional=True, default=None,
                     doc="Optional cache file path. By default the cache is stored under results_path."),
            Argument("legacy_path", [str, None], optional=True, default=None,
                     doc="Previous cal_bandgap output or results directory for independent recovery."),
            Argument("mode", str, optional=True, default="normal",
                     doc="Use normal, effective_mass_only or wavefunction_only. Recovery skips the global gap search."),
            Argument("reuse_spectra", bool, optional=True, default=True,
                     doc="Migrate legacy per-k spectra after validating their identities against solver_options and bands.npz."),
            Argument("verify_band_edges", bool, optional=True, default=True,
                     doc="Verify legacy VBM/CBM positions with fresh real spectra before effective-mass recovery."),
        ]),
    ]


def AtomicData_options_sub():
    doc_r_max = "Cutoff radius (Angstrom) for bond construction in the TB model. Can be a float or a per-species dict."
    doc_er_max = "Cutoff radius for the environment of each site (env-correction models). Default: None."
    doc_oer_max = "Cutoff radius for onsite environment; only used by nnsk models in strain or NRL mode. Default: None."
    doc_pbc = "Periodic boundary condition, bool or list of three bools for x/y/z."

    args = [
        Argument("r_max", [float, int, dict], optional=False, doc=doc_r_max, default=4.0),
        Argument("er_max", [float, int, dict], optional=True, doc=doc_er_max, default=None),
        Argument("oer_max", [float, int, dict], optional=True, doc=doc_oer_max,default=None)
    ]

    return Argument("AtomicData_options", dict, optional=True, sub_fields=args, sub_variants=[], doc="", default=None)


def format_cuts(rcut: Union[Dict[str, Number], Number], decay_w: Number, nbuffer: int) -> Union[Dict[str, Number], Number]:
    if not isinstance(decay_w, Number) or decay_w <= 0:
        raise ValueError("decay_w should be a positive number")

    buffer_addition = decay_w * nbuffer

    if isinstance(rcut, dict):
        return {key: value + buffer_addition for key, value in rcut.items()}
    elif isinstance(rcut, Number):
        return rcut + buffer_addition
    else:
        raise TypeError("rcut should be a dict or a number")

def get_cutoffs_from_model_options(model_options):
    """
    Extract cutoff values from the provided model options.

    This function retrieves the cutoff values `r_max`, `er_max`, and `oer_max` from the `model_options`
    dictionary. It handles different model types such as `embedding`, `nnsk`, and `dftbsk`, ensuring
    that the appropriate cutoff values are provided and valid.

    Parameters:
    model_options (dict): A dictionary containing model configuration options. It may include keys
                          like `embedding`, `nnsk`, and `dftbsk` with their respective cutoff values.

    Returns:
    tuple: A tuple containing the cutoff values (`r_max`, `er_max`, `oer_max`).

    Raises:
    ValueError: If neither `r_max` nor `rc` is provided in `model_options` for embedding.
    AssertionError: If `r_max` is provided outside the `nnsk` or `dftbsk` context when those models are used.

    Logs:
    Error messages if required cutoff values are missing or incorrectly provided.
    """
    r_max, er_max, oer_max = None, None, None
    if model_options.get("embedding",None) is not None:
        # switch according to the embedding method
        embedding = model_options.get("embedding")
        if embedding["method"] == "se2":
            er_max = embedding["rc"]
        elif embedding["method"] in ["slem", "lem"]:
            r_max = embedding["r_max"]
        else:
            log.error("The method of embedding have not been defined in get cutoff functions")
            raise NotImplementedError("The method of embedding have not been defined in get cutoff functions")

    if model_options.get("nnsk", None) is not None:
        assert r_max is None, "r_max should not be provided in outside the nnsk for training nnsk model."
        if model_options["nnsk"]["hopping"].get("rs",None) is not None:
            # 其他方法在模型公式中，已经包含了 +5w 的范围，所以这里为了保险额外加上3w 的范围;
            # 对于两个特例，powerlaw 和 varTang96 的情况，为了和旧版存档的兼容, 模型公式的本身并没有 +5w 的范围，所以这里额外加上8w 的范围。
            if model_options["nnsk"]["hopping"]['method'] in ["powerlaw","varTang96"]:
                r_max = format_cuts(model_options["nnsk"]["hopping"]["rs"], model_options["nnsk"]["hopping"]["w"], 8)
            else:
                r_max = format_cuts(model_options["nnsk"]["hopping"]["rs"], model_options["nnsk"]["hopping"]["w"], 3)

        if model_options["nnsk"]["onsite"].get("rs",None) is not None:
            if  model_options["nnsk"]["onsite"]['method'] == "strain" and model_options["nnsk"]["hopping"]['method'] in ["powerlaw","varTang96"]:
                oer_max = format_cuts(model_options["nnsk"]["onsite"]["rs"], model_options["nnsk"]["onsite"]["w"], 8)
            else:
                oer_max = format_cuts(model_options["nnsk"]["onsite"]["rs"], model_options["nnsk"]["onsite"]["w"], 3)

    elif model_options.get("dftbsk", None) is not None:
        assert r_max is None, "r_max should not be provided other than the dftbsk param section for training dftbsk model."
        r_max = model_options["dftbsk"].get("r_max")

    else:
        # not nnsk not dftbsk, must be only env or E3. the embedding should be provided.
        assert model_options.get("embedding",None) is not None

    return r_max, er_max, oer_max
