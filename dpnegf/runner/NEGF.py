import torch
import ase
import numpy as np
import logging
import json
from contextlib import contextmanager, nullcontext
from typing import Optional, Union
from pyinstrument import Profiler
import os

from dptb.utils.argcheck import get_cutoffs_from_model_options
from dpnegf.negf.negf_utils import gauss_xw
from dpnegf.utils.constants import valence_electron
from dpnegf.negf.ozaki_res_cal import ozaki_residues
from dpnegf.negf.negf_hamiltonian_init import NEGFHamiltonianInit
from dpnegf.utils.elec_struc_cal import ElecStruCal
from dpnegf.utils.precision import torch_default_dtype
from dpnegf.negf.density import Ozaki,Fiori
from dpnegf.negf.device_property import DeviceProperty
from dpnegf.negf.rgf_solver import RGFSolver, rgf_solver_options
from dpnegf.negf.lead_property import LeadProperty, compute_all_self_energy, _has_saved_self_energy
from dpnegf.utils.constants import Boltzmann, eV2J
from dpnegf.utils.make_kpoints import kmesh_sampling_negf
from dpnegf.utils.band_edge import validate_fermi_in_band_gap
from dpnegf.utils.energy_grid import build_energy_grid, uniform_nodes, direct_nodes
from dpnegf.utils.conductance import integrate_conductance
from dpnegf.utils.argcheck import validate_energy_options
from dpnegf.utils.parrallel import (
    _rgf_devices,
    _rgf_chunk_size,
    _rgf_cpu_thread_limits,
    RGFProcessPool,
    validate_rgf_options,
)
from dpnegf.negf.poisson_init import Grid,Interface3D,Dirichlet,Dielectric
from dpnegf.negf.scf_method import PDIISMixer,DIISMixer,BroydenFirstMixer,BroydenSecondMixer,AndersonMixer


log = logging.getLogger(__name__)

def _initialization_device(model, device=None):
    model_device = getattr(model, "device", None)
    if model_device is None:
        model_device = next(model.parameters(), torch.empty(0)).device
    model_device = torch.device(model_device)
    target = torch.device(model_device if device is None else device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Hamiltonian initialization requires cpu or cuda[:index].")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA initialization requested, but CUDA is unavailable.")
        target = torch.device(
            "cuda",
            torch.cuda.current_device() if target.index is None else target.index,
        )
        if target.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {target}.")
    else:
        target = torch.device("cpu")
    if (
        target.type == "cuda"
        and model_device.type == "cuda"
        and model_device.index is None
    ):
        model_device = torch.device("cuda", torch.cuda.current_device())
    if model_device.type != target.type or (
        target.type == "cuda" and model_device.index != target.index
    ):
        raise ValueError(
            f"Model device {model_device} does not match initialization device {target}. "
            "Construct the model with build_model(common_options={'device': ...}); "
            "moving parameters alone may leave DeePTB metadata on the old device."
        )
    return target

@contextmanager
def _profile_to_html(output_path: str):
    profiler = Profiler()
    profiler.start()
    try:
        yield
    finally:
        profiler.stop()

    with open(output_path, 'w') as report_file:
        report_file.write(profiler.output_html())

try:
    from dptb.data import AtomicData, AtomicDataDict
except ImportError:
    raise ImportError("dptb.data is not available. Please install dptb package to use AtomicData.")
    



# TODO : add common class to set all the dtype and precision.

class NEGF(object):
    @torch.no_grad()
    def __init__(self,
                model: torch.nn.Module,
                structure: Union[AtomicData, ase.Atoms, str],
                ele_T: float,
                emin: float=None, emax: float=None, espacing: float=None,
                density_options: dict=None,
                unit: str="eV",
                scf: bool=False, poisson_options: dict=None,
                stru_options: dict=None,eta_lead: float=1e-5,eta_device: float=0.,
                block_tridiagonal: bool=False,
                self_energy_options: Optional[dict] = None,
                rgf_options: Optional[dict] = None,
                hs_cache: Optional[dict] = None,
                output_options: Optional[dict] = None,
                e_fermi: float=None,
                results_path: Optional[str]=None, plot_blocks: Optional[bool]=False,
                AtomicData_options: Optional[dict]=None,
                energy_grid: Optional[dict]=None,
                conductance_options: Optional[dict]=None,
                btd_initialization: str="dense",
                direct_btd_max_mib: Optional[float]=None,
                device: Union[str, torch.device, None]=None,
                trans_eigs_options: Optional[dict] = None,
                **kwargs):

        self.init_device = _initialization_device(model, device)
        # Use an explicitly supplied energy grid; otherwise preserve
        # the legacy uniform-grid configuration.
        self.energy_grid_options = (
            dict(energy_grid)
            if energy_grid is not None
            else {
                "method": "uniform",
                "emin": emin,
                "emax": emax,
                "espacing": espacing,
            }
        )
        self.conductance_options = dict(conductance_options or {})
        self.out_conductance = (output_options or {}).get(
            "conductance",False,)
        self.spin_degeneracy = self.conductance_options.get(
            "spin_degeneracy")
        if self.spin_degeneracy is None:
            self.spin_degeneracy = 1 if hasattr(model, "soc_param") else 2
        validate_energy_options(
            {
                "energy_grid": self.energy_grid_options,
                "conductance_options": self.conductance_options,
                "output_options": output_options or {},
                "ele_T": ele_T,
                "unit": unit,
                "scf": scf,
                "stru_options": stru_options,
            }
        )
        # self.model = model # No need to set model as property for memory saving
        self.results_path = results_path
        self.cdtype = torch.complex128

        # --- unpack the three nested option groups added in the schema refactor ---
        # rgf_options: device placement and energy-loop chunking for the RGF sweep
        rgf_options = dict(rgf_options or {})
        validated_rgf = validate_rgf_options(rgf_options, scf=scf)
        self.cpu_workers = validated_rgf["cpu_workers"]
        self.cpu_threads = validated_rgf["cpu_threads"]
        self.rgf_main_threads = 1 if self.cpu_workers > 1 else self.cpu_threads
        self.rgf_pool_options = {
            name: validated_rgf[name] for name in (
                "startup_timeout", "sync_timeout", "task_timeout",
                "max_pending_results")
        }
        if self.cpu_workers > 1 and rgf_options.get("devices") is None:
            self.rgf_devices = [torch.device("cpu")] * self.cpu_workers
        else:
            self.rgf_devices = _rgf_devices(rgf_options)
        self.rgf_device = self.rgf_devices[0]
        if len(self.rgf_devices) > 1 and scf:
            raise ValueError("Multi-GPU RGF currently requires scf=false.")
        self.e_batch_size = validated_rgf["e_batch_size"]
        if self.cpu_workers > 1 and self.e_batch_size is None:
            self.e_batch_size = 1

        # self_energy_options: solver, cache, and CPU parallelism for the SE sweep
        se_opts = dict(self_energy_options or {})
        self.sgf_solver = se_opts.get("solver", "Sancho-Rubio")
        self.se_numba_jit = se_opts.get("numba_jit", None)
        self.se_info_display = se_opts.get("info_display", False)
        se_cache = dict(se_opts.get("cache", {}) or {})
        self.use_saved_se = se_cache.get("use_saved", False)
        self.self_energy_save_path = se_cache.get("save_path", None)
        # Detected self-energy cache format
        # defaults to HDF5
        self.se_cache_format = "h5"
        se_parallel = dict(se_opts.get("parallel", {}) or {})
        self.cpu_budget = se_parallel.get("cpu_budget", None)
        self.n_workers = se_parallel.get("n_workers", -1)
        self.blas_threads = se_parallel.get("blas_threads", None)
        self.ek_batch_size = se_parallel.get("ek_batch_size", 200)

        # hs_cache: on-disk cache of device H / S
        hs_cache = dict(hs_cache or {})
        self.use_saved_HS = hs_cache.get("use_saved", False)
        self.saved_HS_path = hs_cache.get("save_path", None)

        # The RGF q-loop allocates/frees many small slabs; with the default
        # cudaMalloc-backed caching allocator this fragments quickly on long
        # energy grids. expandable_segments avoids that, but must be set before
        # torch initializes its CUDA context — by the time we get here it's
        # already live, so we can only nudge the user.
        if isinstance(self.rgf_device, torch.device) and self.rgf_device.type == "cuda":
            if "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
                log.warning(
                    "RGF on CUDA can fragment the caching allocator on long energy "
                    "grids. Consider exporting "
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True BEFORE invoking "
                    "dpnegf (must be set before torch's CUDA context initializes)."
                )

        # get the parameters
        self.ele_T = ele_T
        self.kBT = Boltzmann * self.ele_T / eV2J # change to eV
        self.e_fermi = e_fermi
        self.eta_lead = eta_lead; self.eta_device = eta_device
        self.emin = emin; self.emax = emax; self.espacing = espacing
        self.stru_options = stru_options
        self.compute_band_edges = self.stru_options.get("compute_band_edges", False)
        self.poisson_options = poisson_options
        if e_fermi is None or self.compute_band_edges:
            for lead in ["lead_L", "lead_R"]:
                assert self.stru_options[lead].get("kmesh_lead_Ef") is not None, (
                    f"{lead} must have 'kmesh_lead_Ef' set in stru_options"
                     "when calculating a Fermi level or band edges"
                )


        self.pbc = self.stru_options["pbc"]

        if  self.stru_options["lead_L"]["useBloch"] or self.stru_options["lead_R"]["useBloch"]:
            assert self.stru_options["lead_L"]["bloch_factor"] == self.stru_options["lead_R"]["bloch_factor"], "bloch_factor should be the same for both leads in this version"
            self.useBloch = True
            self.bloch_factor = self.stru_options["lead_L"]["bloch_factor"]
        else:
            self.useBloch = False
            self.bloch_factor = [1,1,1]

        # check the consistency of the kmesh and pbc
        assert len(self.pbc) == 3, "pbc should be a list of length 3"
        for i in range(3):
            if self.pbc[i] == False and self.stru_options["kmesh"][i] > 1:
                raise ValueError("kmesh should be 1 for non-periodic direction")
            elif self.pbc[i] == False and self.stru_options["kmesh"][i] == 0:
                self.stru_options["kmesh"][i] = 1
                log.warning(msg="kmesh should be set to 1 for non-periodic direction! Automatically Setting kmesh to 1 in direction {}.".format(i))
            elif self.pbc[i] == True and self.stru_options["kmesh"][i] == 0:
                raise ValueError("kmesh should be > 0 for periodic direction")
            
        if not any(self.pbc):
            self.kpoints,self.wk = np.array([[0,0,0]]),np.array([1.])
        else:
            self.kpoints,self.wk = kmesh_sampling_negf(self.stru_options["kmesh"], 
                                                       self.stru_options["gamma_center"],
                                                     self.stru_options["time_reversal_symmetry"])
        log.info(msg="------ k-point for NEGF -----")
        log.info(msg="Gamma Center: {0}".format(self.stru_options["gamma_center"]))
        log.info(msg="Time Reversal: {0}".format(self.stru_options["time_reversal_symmetry"]))
        log.info(msg="k-points Num: {0}".format(len(self.kpoints)))
        if len(self.wk)<10:
            log.info(msg="k-points: {0}".format(self.kpoints))
            log.info(msg="k-points weights: {0}".format(self.wk))
        log.info(msg="================================")

        self.unit = unit
        self.scf = scf
        self.block_tridiagonal = block_tridiagonal
        self.plot_blocks = plot_blocks
        for lead_tag in ["lead_L", "lead_R"]:
            assert "voltage" in self.stru_options[lead_tag], f"{lead_tag} voltage should be set in stru_options"
            if self.scf:
                if lead_tag in self.poisson_options:
                    if "voltage" in self.poisson_options.get(lead_tag, {}):
                        assert self.stru_options[lead_tag]["voltage"]==self.poisson_options[lead_tag]["voltage"], f"{lead_tag} voltage should be consistent"
                    else:
                        self.poisson_options[lead_tag]["voltage"] = self.stru_options[lead_tag].get("voltage", None)
            else:
                assert self.stru_options[lead_tag]["voltage"] == 0, f"{lead_tag} voltage should be 0 in non-scf calculation"

        # preparing AtomicData_options, including cutoffs
        AtomicData_options = self.update_atomicdata_options(model,AtomicData_options)

        # computing the hamiltonian
        log.info(msg="------------ Hamiltonian Initialization -------------")
        log.info(msg="Hamiltonian initialization device: {0}".format(self.init_device))

        output_path = os.path.join(
            self.results_path, "profile_report_ham_init.html"
        )
        with _profile_to_html(output_path):
            self.negf_hamiltonian = NEGFHamiltonianInit(model=model,
                                                        AtomicData_options=AtomicData_options, 
                                                        structure=structure,
                                                        block_tridiagonal=self.block_tridiagonal,
                                                        pbc_negf = self.pbc, 
                                                        stru_options=self.stru_options,
                                                        unit = self.unit, 
                                                        results_path=self.results_path,
                                                        torch_device = self.init_device,
                                                        use_saved_se = self.use_saved_se,
                                                        self_energy_save_path = self.self_energy_save_path,
                                                        btd_initialization = btd_initialization,
                                                        direct_btd_max_mib = direct_btd_max_mib,)
            # if useBloch is None, structure_leads_fold,bloch_sorted_indices,bloch_R_lists = None,None,None
            struct_device, struct_leads,structure_leads_fold,bloch_sorted_indices,bloch_R_lists = \
                self.negf_hamiltonian.initialize(kpoints=self.kpoints,
                                                block_tridiagnal=self.block_tridiagonal, plot_blocks=self.plot_blocks,\
                                                useBloch=self.useBloch,bloch_factor=self.bloch_factor,
                                                use_saved_HS=self.use_saved_HS, saved_HS_path=self.saved_HS_path)
        self.self_energy_save_path = \
            self.negf_hamiltonian.self_energy_save_path # update the self_energy_save_path in case it is None before
        self.se_cache_format = \
            self.negf_hamiltonian.self_energy_cache_format # update the se_cache_format in case it is None before

        self.free_charge = {} # net charge: hole - electron
        #  Regions for Poisson equation
        ## Dirichlet region: gate and leads
        ## Dielectric region: dielectrics
        ## Doped region: doped atomic sites, usually in leads region
        self.Dirichlet_region = [self.poisson_options[i] for i in self.poisson_options if i.startswith("gate")\
                                    or i.startswith("lead")]
        self.dielectric_region = [self.poisson_options[i] for i in self.poisson_options if i.startswith("dielectric")]
        self.doped_region = [self.poisson_options[i] for i in self.poisson_options if i.startswith("doped")]


        log.info(msg="-------------Fermi level calculation-------------")
        e_fermi = {}; chemiPot = {}
        input_e_fermi = self.e_fermi
        if self.e_fermi is None or self.compute_band_edges:
            with torch_default_dtype(model.dtype):
                elec_cal = ElecStruCal(model=model, device=self.init_device)
            neutral_nel_atom_lead = self.get_nel_atom_lead(struct_leads)
            nel_atom_lead = self.get_nel_atom_lead(
                                    struct_leads,
                                    charge={lead_tag: self.stru_options[lead_tag].get("charge", 0) for lead_tag in ["lead_L", "lead_R"]},
                                )
            log.info(msg="Number of electrons in lead_L: {0}".format(nel_atom_lead["lead_L"]))
            log.info(msg="Number of electrons in lead_R: {0}".format(nel_atom_lead["lead_R"]))
            if self.compute_band_edges:
                self.E_c = {}
                self.E_v = {}
            for lead_tag in ["lead_L", "lead_R"]:
                log.info(msg="-----Calculating electronic structure for {0}-----".format(lead_tag))
                with torch_default_dtype(model.dtype):
                    calculated_e_fermi, e_c, e_v = self._calculate_lead_electronic_structure(
                        elec_cal=elec_cal,
                        lead_tag=lead_tag,
                        structure=struct_leads[lead_tag],
                        nel_atom=nel_atom_lead[lead_tag],
                        neutral_nel_atom=neutral_nel_atom_lead[lead_tag],
                        AtomicData_options=AtomicData_options,
                    )
                if self.compute_band_edges:
                    self.E_c[lead_tag] = e_c
                    self.E_v[lead_tag] = e_v
                if input_e_fermi is None:
                    e_fermi[lead_tag] = calculated_e_fermi
                else:
                    e_fermi[lead_tag] = input_e_fermi
        else:
            e_fermi["lead_L"] = input_e_fermi
            e_fermi["lead_R"] = input_e_fermi
            
        if input_e_fermi is not None:
            log.info(msg="Fermi level is set to {0} from input file".format(self.e_fermi))
        
        if self.compute_band_edges:
            for lead_tag in ["lead_L", "lead_R"]:
                validate_fermi_in_band_gap(
                    e_fermi=e_fermi[lead_tag], 
                    e_c=self.E_c[lead_tag], 
                    e_v=self.E_v[lead_tag], 
                    lead_name=lead_tag
                )
        
        # calculate electrochemical potential
        for lead_tag in ["lead_L", "lead_R"]:
            chemiPot[lead_tag] = e_fermi[lead_tag] - self.stru_options[lead_tag]["voltage"]
        
        self.e_fermi = e_fermi
        self.chemiPot = chemiPot
        log.info(msg="-------------------------------------------------")
        if abs(self.chemiPot["lead_L"]-self.chemiPot["lead_R"]) > 5e-4: # non-zero bias case
            assert abs(self.stru_options["lead_L"]["voltage"]-self.stru_options["lead_R"]["voltage"]) > 5e-4, "This is a heterogeneous system, which is not supported in this version."
            if self.poisson_options["with_Dirichlet_leads"]:
                E_ref = 0.5 * (self.chemiPot["lead_L"] + self.chemiPot["lead_R"]) 
            else: # NanoTCAD style NEGF-Poisson SCF
                E_ref = self.e_fermi["lead_L"]
                # In NanoTCAD Vides, the reference energy is set to the Fermi level of the whole system. Here we set it to the Fermi level of lead_L.
                # In homogeneous case, the Fermi level of lead_L and lead_R are the same, so it does not matter.
            log.info(msg="Non-zero bias case detected.")
            # In this version, dpnegf does not support the heterogeneous case, where the Fermi level is different in the leads
            # because left-lead and right-lead Fermi level are calculated separately, which may be erroneous due to different vaccum level
        else: # zero bias case
            E_ref = self.e_fermi["lead_L"]
            log.info(msg="Zero bias case detected.")

        log.info(msg="Fermi level for lead_L: {0}".format(self.e_fermi["lead_L"]))
        log.info(msg="Fermi level for lead_R: {0}".format(self.e_fermi["lead_R"])) 
        if self.compute_band_edges:
            log.info(msg="Band edges for lead_L: E_c = {0}, E_v = {1}".format(self.E_c["lead_L"], self.E_v["lead_L"]))
            log.info(msg="Band edges for lead_R: E_c = {0}, E_v = {1}".format(self.E_c["lead_R"], self.E_v["lead_R"]))
        log.info(msg="Electrochemical potential for lead_L: {0}".format(self.chemiPot["lead_L"]))
        log.info(msg="Electrochemical potential for lead_R: {0}".format(self.chemiPot["lead_R"]))        
        log.info(msg="Reference energy E_ref: {0}".format(E_ref))
        log.info(msg="=================================================\n")

        # initialize deviceprop and leadprop
        self.deviceprop = DeviceProperty(self.negf_hamiltonian, struct_device, results_path=self.results_path,
                                         efermi=self.e_fermi, chemiPot=chemiPot, E_ref=E_ref,
                                         rgf_device=self.rgf_device)
        self.deviceprop.set_leadLR(
                lead_L=LeadProperty(
                hamiltonian=self.negf_hamiltonian, 
                tab="lead_L", 
                structure=struct_leads["lead_L"], 
                results_path=self.results_path,
                e_T=self.ele_T,
                efermi=self.e_fermi["lead_L"], 
                voltage=self.stru_options["lead_L"]["voltage"],
                E_ref=E_ref,
                useBloch=self.useBloch,
                bloch_factor=self.bloch_factor,
                structure_leads_fold=structure_leads_fold["lead_L"],
                bloch_sorted_indice=bloch_sorted_indices["lead_L"],
                bloch_R_list=bloch_R_lists["lead_L"]
            ),
                lead_R=LeadProperty(
                hamiltonian=self.negf_hamiltonian, 
                tab="lead_R", 
                structure=struct_leads["lead_R"], 
                results_path=self.results_path, 
                e_T=self.ele_T,
                efermi=self.e_fermi["lead_R"], 
                voltage=self.stru_options["lead_R"]["voltage"],
                E_ref=E_ref,
                useBloch=self.useBloch,
                bloch_factor=self.bloch_factor,
                structure_leads_fold=structure_leads_fold["lead_R"],
                bloch_sorted_indice=bloch_sorted_indices["lead_R"],
                bloch_R_list=bloch_R_lists["lead_R"]
            )
        )


        # number of orbitals on atoms in device region
        self.device_atom_norbs = self.negf_hamiltonian.atom_norbs[self.negf_hamiltonian.device_id[0]:self.negf_hamiltonian.device_id[1]]
        left_connected_atom_mask = abs(struct_device.positions[:,2]-min(struct_device.positions[:,2]))<1e-6
        right_connected_atom_mask = abs(struct_device.positions[:,2]-max(struct_device.positions[:,2]))<1e-6

        self.left_connected_orb_mask = torch.tensor( [bool(p) for p, norb in zip(left_connected_atom_mask, self.device_atom_norbs) \
                                                      for _ in range(norb)],dtype=torch.bool)
        self.right_connected_orb_mask = torch.tensor( [bool(p) for p, norb in zip(right_connected_atom_mask, self.device_atom_norbs) \
                                                        for _ in range(norb)],dtype=torch.bool)


        # geting the output settings
        out_opts = dict(output_options or {})
        self.out_trans_eigvals = out_opts.get("trans_eigvals", False)
        self.out_trans_eigchannel = out_opts.get("trans_eigchannel", False)
        self.need_trans_eigs = self.out_trans_eigvals or self.out_trans_eigchannel
        self.trans_eigs_options = dict(trans_eigs_options or {})
        if self.need_trans_eigs:
            if self.trans_eigs_options.get("incoming", "left") not in ("left", "right"):
                raise ValueError("trans_eigs_options.incoming must be left or right")
            if (self.out_trans_eigchannel
                    and self.trans_eigs_options.get("channel_indices") is not None
                    and self.trans_eigs_options.get("n_channels") is not None):
                raise ValueError("channel_indices and n_channels are mutually exclusive")
        self.out_tc = out_opts.get("tc", False) or self.out_conductance
        self.out_dos = out_opts.get("dos", False)
        self.out_density = out_opts.get("density", False)
        self.out_potential = out_opts.get("potential", False)
        self.out_current = out_opts.get("current", False)
        self.out_current_nscf = out_opts.get("current_nscf", False)
        self.out_ldos = out_opts.get("ldos", False)
        self.out_lcurrent = out_opts.get("lcurrent", False)
        assert not (self.out_lcurrent and self.block_tridiagonal)
        transmission_only = (
            not self.scf
            and not self.need_trans_eigs
            and (self.out_tc or self.out_current_nscf or self.out_conductance)
            and not (
                self.out_dos
                or self.out_ldos
                or self.out_density
                or self.out_potential
                or self.out_current
                or self.out_lcurrent
            )
        )
        self.gf_cal_mode = "transmission_only" if transmission_only else "full"
        if self.gf_cal_mode == "transmission_only":
            log.info("using transmission-only recursive Green's function")
        self.out = {}
        if self.compute_band_edges:
            self.out["E_c"] = dict(self.E_c)
            self.out["E_v"] = dict(self.E_v)
        # initialize density class
        self.density_options = density_options
        self.generate_energy_grid()
        # DOS and transmission do not require density integration. In particular,
        # a single transmission energy cannot initialize Fiori's direct integral.
        if not (self.scf or self.out_density or self.out_potential):
            return
        if self.density_options["method"] == "Ozaki":
            self.density = Ozaki(R=self.density_options["R"], 
                                 M_cut=self.density_options["M_cut"], 
                                 n_gauss=self.density_options["n_gauss"])
            
        elif self.density_options["method"] == "Fiori":
            if self.density_options["integrate_way"] == "gauss":
                assert self.density_options["n_gauss"] is not None, "n_gauss should be set for Fiori method using gauss integration"
                self.density = Fiori(n_gauss=self.density_options["n_gauss"],
                                     integrate_way=self.density_options["integrate_way"],
                                     e_grid=self.uni_grid)
            elif self.density_options["integrate_way"] == "direct":
                self.density = Fiori(integrate_way=self.density_options["integrate_way"],
                                     e_grid=self.uni_grid) #calculate the density by integrating the energy window in direct way
            else:
                raise ValueError("integrate_way should be 'gauss' or 'direct' for Fiori method")
        else:
            raise ValueError

    def _calculate_lead_electronic_structure(
            self, elec_cal, lead_tag, structure, nel_atom, neutral_nel_atom, 
            AtomicData_options):

        result = elec_cal.get_fermi_level(
            data=structure,
            nel_atom=nel_atom,
            neutral_nel_atom=neutral_nel_atom,
            meshgrid=self.stru_options[lead_tag]["kmesh_lead_Ef"],
            AtomicData_options=AtomicData_options,
            smearing_method=self.stru_options.get("smearing_method", "FD"),
            temp=self.ele_T,
            eig_solver=self.stru_options.get("eig_solver", "torch"),
            compute_band_edges=self.compute_band_edges,
        )
        if self.compute_band_edges:
            _, e_fermi, e_c, e_v = result
            return e_fermi, e_c, e_v

        _, e_fermi = result
        return e_fermi, None, None

    def generate_energy_grid(self):

        # computing parameters for NEGF
        
        cal_pole = False
        cal_int_grid = False

        if self.scf:
            v_list = [self.stru_options[i].get("voltage", None) for i in self.stru_options if i.startswith("lead")]
            v_list_b = [i == v_list[0] for i in v_list]
            if not all(v_list_b):
                if self.density_options["method"] == "Ozaki": 
                    cal_pole = True
                cal_int_grid = True
        elif self.out_density or self.out_potential:
            if self.density_options["method"] == "Ozaki":
                cal_pole = True
            v_list = [self.stru_options[i].get("voltage", None) for i in self.stru_options if i.startswith("lead")]
            v_list_b = [i == v_list[0] for i in v_list]
            if not all(v_list_b):
                cal_int_grid = True

        if self.out_lcurrent:
            cal_int_grid = True
        
        if self.out_current:
            cal_int_grid = True

        if (self.out_dos or self.out_tc or self.out_current_nscf or self.out_ldos
            or self.need_trans_eigs
            or self.energy_grid_options.get("method") == "clenshaw_curtis"):
            # Energy gird is set relative to Fermi level
            if self.out_conductance or self.energy_grid_options.get("method") == "clenshaw_curtis":
                if abs(self.chemiPot["lead_L"]-self.chemiPot["lead_R"]) > 5e-4:
                    if self.out_conductance:
                        raise ValueError("Conductance calculation is not supported for non-zero bias case in this version.")
                    if self.energy_grid_options.get("method") == "clenshaw_curtis":
                        raise ValueError("Clenshaw-Curtis energy grid is not supported for non-zero bias case in this version.")
                lead = self.conductance_options.get("lead", "lead_L")
                labels = self.conductance_options.get("mu", ["Ef"])
                reference = float(self.deviceprop.E_ref)
                centers = []
                for label in labels:
                    if label == "Ef":
                        absolute = self.e_fermi[lead]
                    elif label == "Ev":
                        absolute = self.E_v[lead]
                    elif label == "Ec":
                        absolute = self.E_c[lead]
                    else:
                        # label is a number that relates to the reference energy
                        centers.append(float(label)) 
                        continue
                    centers.append(absolute - reference)
                self.quadrature_grid = build_energy_grid(
                    self.energy_grid_options, centers, self.ele_T, labels)
                self.uni_grid = torch.from_numpy(self.quadrature_grid.energies.copy())
            elif self.energy_grid_options.get("method") == "direct":
                self.uni_grid = torch.from_numpy(direct_nodes(self.energy_grid_options))
            else:
                self.uni_grid = torch.from_numpy(uniform_nodes(self.energy_grid_options, dtype=torch.float64))
            self.energy_grid = self.uni_grid

                
        if cal_pole and  self.density_options["method"] == "Ozaki":
            self.poles, self.residues = ozaki_residues(M_cut=self.density_options["M_cut"])
            self.poles = 1j* self.poles * self.kBT + self.deviceprop.lead_L.chemiPot - self.deviceprop.chemiPot

        if cal_int_grid:
            xl = torch.tensor(min(v_list)-8*self.kBT, dtype=torch.float64)
            xu = torch.tensor(max(v_list)+8*self.kBT, dtype=torch.float64)
            self.int_grid, self.int_weight = gauss_xw(xl=xl, xu=xu, n=int(self.density_options["n_gauss"]))

    @torch.no_grad()
    def compute(self,
                pcond: Optional[Interface3D]=None) -> Optional[Interface3D]:
        '''
        compute the NEGF calculation, can also from the given Poisson
        '''

        if self.scf:
            if pcond is None:
                # create real-space grid
                grid = self.get_grid(self.poisson_options["grid"],self.deviceprop.structure)

                # create Dirichlet boundary condition region
                Dirichlet_group = []
                for idx in range(len(self.Dirichlet_region)):
                    Dirichlet_init = Dirichlet(self.Dirichlet_region[idx].get("x_range",None).split(':'),\
                                    self.Dirichlet_region[idx].get("y_range",None).split(':'),\
                                    self.Dirichlet_region[idx].get("z_range",None).split(':'))
                    #TODO: when heterogenous Dirichlet conditions are set, the voltage should be set as electrochemical potential(Fermi level + voltage)
                    Dirichlet_init.Ef = -1*float(self.Dirichlet_region[idx].get("voltage",None)) # in unit of eV
                    Dirichlet_group.append(Dirichlet_init)
                
                # create dielectric region          
                dielectric_group = []
                for dd in range(len(self.dielectric_region)):
                    dielectric_init = Dielectric(self.dielectric_region[dd].get("x_range",None).split(':'),\
                                                 self.dielectric_region[dd].get("y_range",None).split(':'),\
                                                 self.dielectric_region[dd].get("z_range",None).split(':'))
                    dielectric_init.eps = float(self.dielectric_region[dd].get("relative permittivity",None))
                    dielectric_group.append(dielectric_init) 

                # create interface
                pcond = Interface3D(grid,Dirichlet_group,dielectric_group)
                pcond.get_potential_eps(Dirichlet_group+dielectric_group)
                atom_gridpoint_index =  list(pcond.grid.atom_index_dict.values()) # atomic site index in the grid
                for dp in range(len(self.doped_region)):
                    pcond.get_fixed_charge(self.doped_region[dp].get("x_range",None).split(':'),\
                                           self.doped_region[dp].get("y_range",None).split(':'),\
                                           self.doped_region[dp].get("z_range",None).split(':'),\
                                           self.doped_region[dp].get("charge",None),\
                                           atom_gridpoint_index)

                #initial guess for electrostatic potential
                log.info(msg="-----Initial guess for electrostatic potential----")
                pcond.solve_poisson_NRcycle(method=self.poisson_options['solver'],\
                                                        tolerance=self.poisson_options['tolerance'],\
                                                        dtype=self.poisson_options['poisson_dtype'])
                log.info(msg="-------------------------------------------\n")

            else:
                log.info(msg="Using the given Poisson condition for NEGF-Poisson SCF")

            assert isinstance(pcond, Interface3D)
            self.poisson_negf_scf(interface_poisson=pcond,
                                  atom_gridpoint_index=list(pcond.grid.atom_index_dict.values()),
                                  err=self.poisson_options['err'],
                                  max_iter=self.poisson_options['max_iter'],
                                  mix_rate=self.poisson_options['mix_rate'],
                                  tolerance=self.poisson_options['tolerance'])
            
            # calculate transport properties with converged potential
            self.negf_compute(scf_require=False,Vbias=self.potential_at_orb)
        
            return pcond

        # otherwise, the non-self-consistent calculation is performed
        assert not self.scf
        output_path = os.path.join(self.results_path, "profile_report_negf.html")
        with _profile_to_html(output_path):
            self.negf_compute(scf_require=False,Vbias=None)
        
        return None

    def poisson_negf_scf(self,interface_poisson,atom_gridpoint_index,err=1e-6,max_iter=1000,
                         mix_method:str='linear', mix_rate:float=0.3, tolerance:float=1e-7,Gaussian_sigma:float=3.0):

        
        # profiler.start() 
        max_diff_phi = 1e30
        max_diff_list = [] 
        iter_count=0
        mix_method_list = ['linear', 'PDIIS', 'DIIS', 'BroydenFirst', 'BroydenSecond', 'Anderson']
        if mix_method not in mix_method_list:
            raise ValueError("mix_method should be one of {}".format(mix_method_list))
        else:
        # initialize the mixer
            log.info(msg="Using {} mixing method for NEGF-Poisson SCF".format(mix_method))
            if mix_method == 'PDIIS':
                mixer = PDIISMixer(init_x=interface_poisson.phi.copy(), mix_rate=mix_rate)
            elif mix_method == 'DIIS':
                mixer = DIISMixer(max_hist=6, alpha=0.2)
            elif mix_method == 'BroydenFirst':
                mixer = BroydenFirstMixer(init_x=interface_poisson.phi, alpha=mix_rate)
            elif mix_method == 'BroydenSecond':
                mixer = BroydenSecondMixer(shape=interface_poisson.phi.shape, max_hist=8, alpha=mix_rate)
            elif mix_method == 'Anderson':
                mixer = AndersonMixer(m=5, alpha=0.2)
            elif mix_method == 'linear':
                mixer = None

   

        # Gummel type iteration
        while max_diff_phi > err:
            # update Hamiltonian by modifying onsite energy with potential
            self.potential_at_atom = interface_poisson.phi[atom_gridpoint_index]
            self.potential_at_orb = torch.cat([torch.full((norb,), p) for p, norb\
                                                in zip(self.potential_at_atom, self.device_atom_norbs)])              
            self.negf_compute(scf_require=True,Vbias=self.potential_at_orb)
            # Vbias makes sense for orthogonal basis as in NanoTCAD
            # TODO: check if Vbias makes sense for non-orthogonal basis 
            # TODO: check the sign of free_charge
            # TODO: check the spin degenracy
            # TODO: add k summation operation
            free_charge_allk = torch.zeros_like(torch.tensor(self.device_atom_norbs))
            for ik,k in enumerate(self.kpoints):
                free_charge_allk += np.real(self.free_charge[str(k)].cpu().numpy()) * self.wk[ik]
            interface_poisson.free_charge[atom_gridpoint_index] = free_charge_allk
            

            interface_poisson.phi_old = interface_poisson.phi.copy()
            max_diff_phi = interface_poisson.solve_poisson_NRcycle(method=self.poisson_options['solver'],\
                                                                tolerance=tolerance,\
                                                                dtype=self.poisson_options['poisson_dtype'])
            if mix_method == 'linear':
                interface_poisson.phi = interface_poisson.phi + mix_rate*(interface_poisson.phi_old-interface_poisson.phi)
            elif mix_method == 'DIIS':
                residual = interface_poisson.phi - interface_poisson.phi_old
                interface_poisson.phi = mixer.update(interface_poisson.phi.copy(), residual)
            elif mix_method == 'PDIIS':
                interface_poisson.phi = mixer.update(interface_poisson.phi.copy())
            elif mix_method == 'BroydenFirst':
                residual = interface_poisson.phi - interface_poisson.phi_old
                interface_poisson.phi = mixer.update(f = residual) # fixed point problem: f defined as F(\phi)-\phi =0
            elif mix_method == 'BroydenSecond':
                residual = interface_poisson.phi - interface_poisson.phi_old
                interface_poisson.phi = mixer.update(interface_poisson.phi.copy(), residual)
            elif mix_method == 'Anderson':
                interface_poisson.phi = mixer.update(interface_poisson.phi.copy(), interface_poisson.phi_old.copy())

            iter_count += 1 # Gummel type iteration
            log.info(f"Poisson-NEGF iteration: {iter_count}")
            log.info(f"Potential Diff Maximum: {max_diff_phi:>12.8e}\n")
            max_diff_list.append(max_diff_phi)

            if max_diff_phi <= err:
                log.info(msg="Poisson-NEGF SCF Converges Successfully!")
            if max_diff_phi > 1e8:
                raise RuntimeError("Poisson-NEGF iteration diverges, max_diff_phi = {}".format(max_diff_phi))
            if np.isnan(max_diff_phi):
                raise RuntimeError("Poisson-NEGF iteration diverges, max_diff_phi = {}".format(max_diff_phi))
                

            if iter_count > max_iter:
                log.warning(msg="Warning! Poisson-NEGF iteration exceeds the upper limit of iterations {}".format(int(max_iter)))
                break
                # profiler.stop()
                # with open('profile_report.html', 'w') as report_file:
                #     report_file.write(profiler.output_html())
                # break

        self.poisson_out = {}
        self.poisson_out['potential'] = torch.tensor(interface_poisson.phi)
        self.poisson_out['potential_at_atom'] = self.potential_at_atom
        self.poisson_out['grid_point_number'] = interface_poisson.grid.Np
        self.poisson_out['grid'] = torch.tensor(interface_poisson.grid.grid_coord)
        self.poisson_out['free_charge_at_atom'] = torch.tensor(interface_poisson.free_charge[atom_gridpoint_index])
        self.poisson_out['max_diff_list'] = torch.tensor(max_diff_list)
        torch.save(self.poisson_out, self.results_path+"/poisson.out.pth")



        # output the profile report in html format
        # if iter_count <= max_iter: 
        #     profiler.stop()
        #     with open('profile_report.html', 'w') as report_file:
        #         report_file.write(profiler.output_html())、

    def prepare_self_energy(self, scf_require: bool) -> None:
        """
        Prepares the self-energy for the NEGF calculation.

        Depending on the calculation settings, this method either loads previously saved self-energy data
        or computes and saves new self-energy values for the device leads. The computation method varies
        based on whether self-consistent field (SCF) calculations are required and whether Dirichlet boundary
        conditions are applied to the leads.

        Parameters:
        ----------
            scf_require (bool): Indicates whether SCF calculations are required.
        """
        # self energy calculation
        log.info(msg="------Self-energy calculation------")
        if self.use_saved_se:
            log.info("Self-energy method: saved cache (solver=%s was not run).", self.sgf_solver)
        elif self.sgf_solver == "Boundary-Schur":
            log.info("Self-energy method: Boundary-Schur (fallback to Sancho-Rubio when needed).")
        else:
            log.info("Self-energy method: %s", self.sgf_solver)
        if  self.self_energy_save_path is None:
            self.self_energy_save_path = os.path.join(self.results_path, "self_energy") 
        os.makedirs(self.self_energy_save_path, exist_ok=True)

        if self.use_saved_se:
            assert _has_saved_self_energy(self.self_energy_save_path), "No saved self-energy found in {}".format(self.self_energy_save_path)
            log.info(msg="Using saved self-energy from {}".format(self.self_energy_save_path))
            log.info(msg="Ensure the saved self-energy is consistent with the current calculation setting!")
        else:
            log.info(msg="Calculating self-energy and saving to {}".format(self.self_energy_save_path))
            if scf_require and self.poisson_options["with_Dirichlet_leads"]:
                # For the Dirichlet leads, the self-energy of the leads is only calculated once and saved.
                # In each iteration, the self-energy of the leads is not updated.
                # for ik, k in enumerate(self.kpoints):
                #     for e in self.density.integrate_range:
                #         self.deviceprop.lead_L.self_energy(kpoint=k, energy=e, eta_lead=self.eta_lead, save=True)
                #         self.deviceprop.lead_R.self_energy(kpoint=k, energy=e, eta_lead=self.eta_lead, save=True)
                compute_all_self_energy(self.eta_lead, self.deviceprop.lead_L, self.deviceprop.lead_R,
                                        self.kpoints, self.density.integrate_range, self.self_energy_save_path,
                                        ek_batch_size=self.ek_batch_size,
                                        cpu_budget=self.cpu_budget, n_workers=self.n_workers,
                                        se_numba_jit=self.se_numba_jit,
                                        blas_threads=self.blas_threads,
                                        method=self.sgf_solver)
            elif not self.scf:
                # In non-scf case, the self-energy of the leads is calculated for each energy point in the energy grid.
                compute_all_self_energy(self.eta_lead, self.deviceprop.lead_L, self.deviceprop.lead_R,
                                        self.kpoints, self.uni_grid, self.self_energy_save_path,
                                        ek_batch_size=self.ek_batch_size,
                                        cpu_budget=self.cpu_budget, n_workers=self.n_workers,
                                        se_numba_jit=self.se_numba_jit,
                                        blas_threads=self.blas_threads,
                                        method=self.sgf_solver)
        log.info(msg="-----------------------------------\n")



    def compute_rgf_chunk(self, e_chunk, k, ik, Vbias, energy_offset=0):
        return RGFSolver(self.deviceprop, rgf_solver_options(self)).compute_rgf_chunk(
            e_chunk, k, ik, Vbias, energy_offset, out=self.out)

    def negf_compute(self, scf_require=False, Vbias=None):
        """Prepare inputs and workers, run the sweep, and save combined outputs."""
        assert scf_require is not None, "scf_require should be set to True or False"
        self.out['k']=[];self.out['wk']=[]
        if hasattr(self, "uni_grid"): 
            self.out["uni_grid"] = self.uni_grid # compatibility alias, possibly non-unifrom
            self.out["energy_grid"] = self.uni_grid # compatibility alias, possibly non-unifrom
            self.out["E_ref"] = float(self.deviceprop.E_ref)
            self.out["energy_grid_options"] = dict(self.energy_grid_options)
        if hasattr(self, "quadrature_grid"):
            self.out["energy_grid_metadata"] = self.quadrature_grid.metadata()

        # Self-Energy Calculaiton or Loading
        self.prepare_self_energy(scf_require)

        pool_context = (
            RGFProcessPool.from_runner(self)
            if self.cpu_workers > 1 or len(self.rgf_devices) > 1
            else nullcontext()
        )
        with pool_context as rgf_pool:
            self._negf_compute(scf_require, Vbias, rgf_pool=rgf_pool)

        if scf_require==False:
            self.out["k"] = np.array(self.out["k"])
            if "T_k" in self.out:
                self.out['T_avg'] = torch.as_tensor(self.out["wk"], dtype=torch.float64) @ torch.stack(
                    list(self.out["T_k"].values())).cpu()
            if self.out_conductance:
                records = integrate_conductance(self.out["T_avg"], self.quadrature_grid, self.spin_degeneracy)
                for record in records:
                    record["E_ref_eV"] = float(self.deviceprop.E_ref)
                    record["mu_absolute_eV"] = record["mu_eV"] + record["E_ref_eV"]
                self.out["conductance"] = records
                with open(os.path.join(self.results_path, "conductance.json"), 'w') as f:
                    json.dump(records, f, indent=2)
                log.info("Landauer conductance (G/G0): %s", [r["G_over_G0"] for r in records])
            # TODO:check the following code for multiple k points calculation
            if self.out_current_nscf:
                self.out["BIAS_POTENTIAL_NSCF"], self.out["CURRENT_NSCF"] = self.compute_current_nscf(self.uni_grid, self.out["T_avg"])
            torch.save(self.out, self.results_path+"/negf.out.pth")

    def _negf_compute(self, scf_require=False, Vbias=None, *, rgf_pool=None):
        """Run k/energy sweeps using prepared inputs and the optional worker pool.

        The caller owns self-energy preparation, pool lifetime, and final
        output. Parallel batches run in the pool's independent RGF solvers.
        """
        for ik, k in enumerate(self.kpoints):

            self.out['k'].append(k)
            self.out['wk'].append(self.wk[ik])
            self.free_charge.update({str(k):torch.zeros_like(torch.tensor(self.device_atom_norbs),
                                    dtype=torch.complex128, device=self.rgf_device)})
            log.info(f"Properties computation at k = ({', '.join([f'{kk:>6.4f}' for kk in k])})")

            if scf_require:
                if self.density_options["method"] == "Fiori":
                    if not self.poisson_options["with_Dirichlet_leads"]:
                        # Follow the NanoTCAD convention for NEGF-Poisson SCF
                        # without Dirichlet leads, the voltage is set as the average of the potential at the most left and right parts
                        for ll in self.stru_options.keys():
                            if ll.startswith("lead"):
                                if Vbias is not None  and self.density_options["method"] == "Fiori":
                                    # set voltage as -1*potential_at_orb[0] and -1*potential_at_orb[-1] for self-energy same as in NanoTCAD
                                    if ll == 'lead_L' :
                                        getattr(self.deviceprop, ll).voltage = Vbias[self.left_connected_orb_mask].mean()
                                        # getattr(self.deviceprop, ll).voltage = Vbias[0]
                                    else:
                                        getattr(self.deviceprop, ll).voltage = Vbias[self.right_connected_orb_mask].mean()
                                        # getattr(self.deviceprop, ll).voltage = Vbias[-1]
                    else:
                        # TODO: consider the case with heterogeneous Dirichlet leads
                        # In this case, the Dirichlet conditions in leads and gate are set as electrochemical potential(Fermi level + voltage)
                        for lead_tag in ["lead_L", "lead_R"]:
                            assert getattr(self.deviceprop, lead_tag).voltage == self.stru_options[lead_tag]["voltage"]

                    if self.negf_hamiltonian.subblocks is None:
                            self.negf_hamiltonian.subblocks = self.negf_hamiltonian.get_hs_device(only_subblocks=True)

                    self.density.density_integrate_Fiori(
                        e_grid = self.uni_grid,
                        kpoint=k,
                        Vbias=Vbias,
                        block_tridiagonal=self.block_tridiagonal,
                        subblocks=self.negf_hamiltonian.subblocks,
                        integrate_way = self.density_options["integrate_way"],
                        deviceprop=self.deviceprop,
                        device_atom_norbs=self.device_atom_norbs,
                        potential_at_atom = self.potential_at_atom,
                        with_Dirichlet_leads = self.poisson_options["with_Dirichlet_leads"],
                        free_charge = self.free_charge,
                        eta_lead = self.eta_lead,
                        eta_device = self.eta_device,
                        E_ref = self.deviceprop.E_ref,
                        self_energy_save_path = self.self_energy_save_path,
                        self_energy_method = self.sgf_solver,
                        )
                else:
                    # TODO: add Ozaki support for NanoTCAD-style SCF
                    raise ValueError("Ozaki method does not support Poisson-NEGF SCF in this version.")


            # in non-scf case, computing properties in uni_gird
            else:
                if hasattr(self, "uni_grid"):
                    if self.scf:
                        # SCF branch keeps per-E iteration: lead.voltage is mutated per energy,
                        # which makes per-E self_energy unavoidable.
                        output_freq = int(len(self.uni_grid)/10)
                        if output_freq == 0: output_freq = 1
                        for ie, e in enumerate(self.uni_grid):
                            if ie % output_freq == 0:
                                log.info(f" computing green's function at e = {float(e):>6.3f}")
                            if not self.poisson_options["with_Dirichlet_leads"]:
                                for ll in self.stru_options.keys():
                                    if ll.startswith("lead") and\
                                        Vbias is not None  and\
                                        self.density_options["method"] == "Fiori":
                                            # set voltage as -1*potential_at_orb[0] and -1*potential_at_orb[-1] for self-energy same as in NanoTCAD
                                            if ll == 'lead_L':
                                                getattr(self.deviceprop, ll).voltage = Vbias[self.left_connected_orb_mask].mean()
                                            else:
                                                getattr(self.deviceprop, ll).voltage = Vbias[self.right_connected_orb_mask].mean()
                            else:
                                # TODO: consider the case with heterogeneous Dirichlet leads
                                # In this case, the Dirichlet conditions in leads and gate are set as electrochemical potential(Fermi level + voltage)
                                assert getattr(self.deviceprop, "lead_L").voltage == self.stru_options["lead_L"]["voltage"]
                                assert getattr(self.deviceprop, "lead_R").voltage == self.stru_options["lead_R"]["voltage"]

                            for ll in self.stru_options.keys():
                                if ll.startswith("lead"):
                                    getattr(self.deviceprop, ll).self_energy(
                                        energy=e,
                                        kpoint=k,
                                        eta_lead=self.eta_lead,
                                        method=self.sgf_solver,
                                        save_path=self.self_energy_save_path,
                                        save_format=self.se_cache_format,
                                        se_info_display=self.se_info_display
                                        )

                            with _rgf_cpu_thread_limits(
                                    self.rgf_main_threads if self.rgf_device.type == "cpu" else None):
                                self.deviceprop.cal_green_function(
                                    energy=e, kpoint=k,
                                    eta_device=self.eta_device,
                                    block_tridiagonal=self.block_tridiagonal,
                                    Vbias=Vbias,
                                    need_lesser=False,
                                    need_greater=False,
                                    need_gr_lc=False,
                                    need_trans_eigs=self.need_trans_eigs,
                                    )

                            if self.need_trans_eigs:
                                self.store_trans_eigs(k, ik)
                            if self.out_dos:
                                self.out.setdefault('DOS', {}).setdefault(str(k), []).append(self.compute_DOS(k))
                            if self.out_tc or self.out_current_nscf:
                                self.out.setdefault('T_k', {}).setdefault(str(k), []).append(self.compute_TC(k))
                            if self.out_ldos:
                                self.out.setdefault('LDOS', {}).setdefault(str(k), []).append(self.compute_LDOS(k))
                    else:
                        with _rgf_cpu_thread_limits(
                                self.rgf_main_threads if self.rgf_device.type == "cpu" else None):
                            if rgf_pool is not None:
                                rgf_pool.run_energy_loop(self.uni_grid, k, ik, Vbias, self.out)
                            else:
                                chunk = _rgf_chunk_size(self, len(self.uni_grid), k, Vbias)
                                for e_chunk in torch.split(self.uni_grid, chunk):
                                    self.compute_rgf_chunk(e_chunk, k, ik, Vbias)

                    # over energy loop in uni_gird
                    # The following code is for output properties before NEGF ends
                    # TODO: check following code for multiple k points calculation

                    if self.out_density or self.out_potential:
                        if self.density_options["method"] == "Ozaki":
                            prop_DM_eq = self.out.setdefault('DM_eq', {})
                            prop_DM_neq = self.out.setdefault('DM_neq', {})
                            prop_DM_eq[str(k)], prop_DM_neq[str(k)] = self.compute_density_Ozaki(k,Vbias)
                        elif self.density_options["method"] == "Fiori":
                            log.warning("Fiori method is under test in this version.")
                            try:
                                if self.negf_hamiltonian.subblocks is None:
                                    self.negf_hamiltonian.subblocks = \
                                        self.negf_hamiltonian.get_hs_device(only_subblocks=True)

                                self.density.density_integrate_Fiori(
                                    e_grid = self.uni_grid,
                                    kpoint=k,
                                    Vbias=Vbias,
                                    block_tridiagonal=self.block_tridiagonal,
                                    subblocks=self.negf_hamiltonian.subblocks,
                                    integrate_way = self.density_options["integrate_way"],
                                    deviceprop=self.deviceprop,
                                    device_atom_norbs=self.device_atom_norbs,
                                    potential_at_atom = self.potential_at_atom,
                                    free_charge = self.free_charge,
                                    eta_lead = self.eta_lead,
                                    eta_device = self.eta_device,
                                    self_energy_method = self.sgf_solver,
                                    )
                                prop_freecharge = self.out.setdefault('FREE_CHARGE', {})
                                prop_freecharge[str(k)] = self.free_charge[str(k)]
                            except:
                                log.warning("Free charge output has some problems.")
                        else:
                            raise ValueError("Unknown method for density calculation.")
                    if self.out_potential:
                        pass
                    # SCF branch appended per-E scalars (stack→[E]); non-SCF branch appended per-chunk [b] tensors (cat→[E]).
                    reduce_fn = torch.stack if self.scf else torch.cat
                    if self.out_dos:
                        self.out["DOS"][str(k)] = reduce_fn(self.out["DOS"][str(k)])
                    if self.out_tc or self.out_current_nscf:
                        self.out["T_k"][str(k)] = reduce_fn(self.out["T_k"][str(k)])
                    if self.out_ldos:
                        # Non-SCF: list of [b, na] → [E, na]. SCF: list of [na] → [E, na].
                        self.out["LDOS"][str(k)] = reduce_fn(self.out["LDOS"][str(k)])
                    # if self.out_current_nscf:
                    #     self.out["BIAS_POTENTIAL_NSCF"], self.out["CURRENT_NSCF"] = self.compute_current_nscf(k, self.uni_grid, self.out["TC"])
                    # computing properties that are not functions of E (improvement can be made here in properties related to integration of energy window of fermi functions)
                    if self.out_current:
                        pass

                    # TODO: check the following code for multiple k points calculation
                    if self.out_lcurrent:
                        lcurrent = 0
                        log.info(f"Properties computation at k = ({', '.join([f'{kk:>6.4f}' for kk in k])})")
                        for i, e in enumerate(self.int_grid):
                            log.info(f" computing green's function at e = {float(e):>6.3f}")
                            for ll in self.stru_options.keys():
                                if ll.startswith("lead"):
                                    getattr(self.deviceprop, ll).self_energy(
                                        energy=e,
                                        kpoint=k,
                                        eta_lead=self.eta_lead,
                                        method=self.sgf_solver,
                                        save_path=self.self_energy_save_path,
                                        save_format=self.se_cache_format,
                                        se_info_display=self.se_info_display
                                        )

                            self.deviceprop.cal_green_function(
                                energy=e,
                                kpoint=k,
                                eta_device=self.eta_device,
                                block_tridiagonal=self.block_tridiagonal,
                                need_lesser=True, # set to True for gn
                                need_greater=False,
                                need_gr_lc=False,
                                )

                            lcurrent += self.int_weight[i] * self.compute_lcurrent(k)

                        prop_local_current = self.out.setdefault('LOCAL_CURRENT', {})
                        prop_local_current[str(k)] = lcurrent

    def get_grid(self,grid_info,structase):
        x_start,x_end,x_num = grid_info.get("x_range",None).split(':')
        xg = np.linspace(float(x_start),float(x_end),int(x_num))

        y_start,y_end,y_num = grid_info.get("y_range",None).split(':')
        yg = np.linspace(float(y_start),float(y_end),int(y_num))
        # yg = np.array([(float(y_start)+float(y_end))/2]) # TODO: temporary fix for 2D case

        z_start,z_end,z_num = grid_info.get("z_range",None).split(':')
        zg = np.linspace(float(z_start),float(z_end),int(z_num))

        device_atom_coords = structase.get_positions()
        xa,ya,za = device_atom_coords[:,0],device_atom_coords[:,1],device_atom_coords[:,2]

        # grid = Grid(xg,yg,zg,xa,ya,za)
        grid = Grid(xg,yg,za,xa,ya,za) #TODO: change back to zg
        return grid     

    def get_nel_atom_lead(self, struct_leads, charge:float=None):
        nel_atom = self.stru_options.get("nel_atom", None)
        if nel_atom is None:
            log.warning(msg="nel_atom is None, using valence electron number by default")
        nel_atom_lead = {}
        for lead_tag in ["lead_L", "lead_R"]:
            nel_atom_lead[lead_tag] = {}
            unique_elements = struct_leads[lead_tag].get_chemical_symbols()
            for elem in unique_elements:
                if nel_atom is None:
                    if elem not in valence_electron:
                        raise ValueError(f"Element {elem} is not in the valence electron dictionary")
                    nel_atom_lead[lead_tag][elem] = valence_electron[elem]
                else:
                    if elem not in nel_atom:
                        raise ValueError(f"Element {elem} is not in the nel_atom dictionary")
                    nel_atom_lead[lead_tag][elem] = nel_atom[elem]
            # subtract dope charge if the lead is doped
            if charge is not None:
                assert charge.get(lead_tag) is not None, f"Charge for {lead_tag} is not provided"
                if isinstance(charge[lead_tag], (int, float)):
                    if charge[lead_tag] < 0:
                        log.info(msg=f"p doping detected in {lead_tag}, fixed_charge = {charge[lead_tag]}")
                    elif charge[lead_tag] > 0:
                        log.info(msg=f"n doping detected in {lead_tag}, fixed_charge = {charge[lead_tag]}")
                    else:
                        log.warning(msg=f"No doping detected in {lead_tag}, fixed_charge = {charge[lead_tag]}")
                else:
                    raise ValueError(f"Charge for {lead_tag} should be a number, got {type(charge[lead_tag])}")
                nel_atom_lead[lead_tag] = {elem: nel_atom_lead[lead_tag][elem] + charge[lead_tag] for elem in nel_atom_lead[lead_tag]}

        return nel_atom_lead  

    @staticmethod
    def update_atomicdata_options(model,AtomicData_options: dict=None) -> dict:
        """
        Updates or initializes the AtomicData_options dictionary based on the provided model.

        If AtomicData_options is not provided, it extracts cutoff values from the model's options
        using `get_cutoffs_from_model_options` and constructs the dictionary. If AtomicData_options
        is provided, a warning is logged to indicate potential inconsistency with the model options.

        The function logs the resulting AtomicData_options in a formatted and indented manner.

        Parameters:
        ----------
            model: The model object containing model_options used to extract cutoff values.
            AtomicData_options (dict, optional): Dictionary of atomic data options. If None, it will be generated.

        Returns:
        -------
            dict: The updated or initialized AtomicData_options dictionary.
        """
        if AtomicData_options is None:
            # get the cutoffs from model options
            r_max, er_max, oer_max  = get_cutoffs_from_model_options(model.model_options)
            AtomicData_options = {'r_max': r_max, 'er_max': er_max, 'oer_max': oer_max}
        else:
            log.warning(msg="AtomicData_options is extracted from NEGF input file. " \
                            "This may be not consistent with the model options. " \
                            "Please be careful and check the cutoffs.")
        formatted = json.dumps(AtomicData_options, indent=4)
        indented = '\n'.join(' ' * 15 + line for line in formatted.splitlines())
        log.info("The AtomicData_options is:\n%s", indented)

        return AtomicData_options

    
    def fermi_dirac(self, x) -> torch.Tensor:
        return 1 / (1 + torch.exp(x / self.kBT))
    
    def compute_properties(self, kpoint, properties):
        
        # for k in self.kpoints:
        #     ik = update_kmap(self.results_path, kpoint=k)
        for p in properties:
            # log.info(msg="Computing {0} at k = {1}".format(p, k))
            prop: list = self.out.setdefault(p, [])
            prop.append(getattr(self, "compute_"+p)(kpoint))


    def compute_DOS(self, kpoint):
        return self.deviceprop.dos
    
    def compute_TC(self, kpoint):
        return self.deviceprop.tc
    
    def store_trans_eigs(self, kpoint, ik, energy_offset=0):
        return self.deviceprop.store_trans_eigs(
            kpoint, ik, self.out,
            trans_eigs_options=self.trans_eigs_options,
            out_trans_eigvals=self.out_trans_eigvals,
            out_trans_eigchannel=self.out_trans_eigchannel,
            eta_lead=self.eta_lead,
            energy_offset=energy_offset,
        )

    def compute_LDOS(self, kpoint):
        return self.deviceprop.ldos
    
    def compute_current_nscf(self, ee, tc):
        return self.deviceprop._cal_current_nscf_(ee, tc)

    def compute_density_Ozaki(self, kpoint,Vbias):
        DM_eq, DM_neq = self.density.integrate(
            deviceprop=self.deviceprop,
            kpoint=kpoint,
            Vbias=Vbias,
            block_tridiagonal=self.block_tridiagonal,
            eta_lead=self.eta_lead,
            self_energy_method=self.sgf_solver,
        )
        return DM_eq, DM_neq
     

    def compute_current(self, kpoint):
        self.deviceprop.cal_green_function(e=self.int_grid, 
                                           kpoint=kpoint, 
                                           eta_device=self.eta_device,
                                           block_tridiagonal=self.block_tridiagonal,
                                           need_lesser=False, # set to True for gn
                                           need_greater=False,
                                           need_gr_lc=False,)
        return self.deviceprop.current
    
    def compute_lcurrent(self, kpoint):
        return self.deviceprop.lcurrent


    def SCF(self):
        pass
