import copy
from dpnegf.negf.recursive_green_cal import (
    recursive_gf,
    recursive_gf_transmission_only,
)
import logging
import torch
import os
from typing import Union
from dpnegf.negf.negf_utils import update_kmap, update_temp_file,gauss_xw, leggauss
from dpnegf.negf.density import Ozaki
from dpnegf.utils.constants import Boltzmann, eV2J,pi
import numpy  as np
from scipy.integrate import simpson
import matplotlib.pyplot as plt



"""
a Device object for calculating the Green's function, current, density of states, local density of states, and local current.
"""
log = logging.getLogger(__name__)


def _build_s_in_batched(hd, seinL, seinR, idx0, idy0, idx1, idy1):
    '''Allocate per-block [B, n_q, n_q] zeros and inject the corner self-energy slices.

    Mirrors the scalar construction in cal_green_function (the seinL/seinR fed in
    here are the already-scaled 1j*(seL - seL.mH) * f tensors of shape [B,n,n]).
    '''
    B = seinL.shape[0]
    s_in = [torch.zeros((B,) + tuple(blk.shape), dtype=torch.complex128, device=blk.device) for blk in hd]
    s_in[0][:, :idx0, :idy0] = s_in[0][:, :idx0, :idy0] + seinL[:, :idx0, :idy0]
    s_in[-1][:, -idx1:, -idy1:] = s_in[-1][:, -idx1:, -idy1:] + seinR[:, -idx1:, -idy1:]
    return s_in


class DeviceProperty(object):
    '''Device object for NEGF calculation

        a device object for NEGF (Non-Equilibrium Green's Function)
        calculations, which includes methods for computing Green's functions, calculating current, density
        of states, local density of states, and more.
        
        Property
        ----------
        greenfuncs
            a dictionary that contains the Green's function and its related variables.
        hamiltonian
             the Hamiltonian matrix of a system. 
        structure
            an object of the "ase.Atoms" class. 
        results_path
            a string that specifies the path where the results of thecalculations will be saved.    
        e_T 
            electron temperature in Kelvin.
        efermi
            the Fermi energy level. 
        mu
            the chemical potential of the device.
        dos
            the density of states (DOS) with spin multiplicity.
        ldos    
            the local density of states (LDOS) with spin multiplicity.
        current
            the current between the left and right leads.
        lcurrent
            the local current between different atoms.
        tc
            trasmission coefficient.
        various Green's functions tags
            see the docstring of the RGF class for details.

        Methods
        -------
        set_leadLR
            initialize the left and right lead in Device object
        cal_green_function
            computes the Green's function for a given energy and k-point in device.
        _cal_current_
            calculate the current based on the voltage difference
        _cal_current_nscf_
            calculates the non self consistent field (nscf) current.
        fermi_dirac
            calculates the Fermi-Dirac distribution function for a given energy.
        _cal_tc_
            calculate the transmission coefficient
        _cal_dos_
            calculate the density of states
        _cal_ldos_
            calculate the local density of states
        _cal_local_current_
            calculate the local current between different atoms
        _cal_density_
            calculate density matrix     
        
    '''    
    def __init__(self, hamiltonian, structure, results_path, e_T=300,
                 efermi: dict=None, chemiPot: dict=None, E_ref: float=None,
                 rgf_device: Union[str, torch.device]="cpu") -> None:
        self.greenfuncs = 0
        self.hamiltonian = hamiltonian
        self.structure = structure # ase Atoms
        self.results_path = results_path
        self.cdtype = torch.complex128
        if isinstance(rgf_device, str):
            rgf_device = torch.device(rgf_device)
        self.rgf_device = rgf_device
        self.kBT = Boltzmann * e_T / eV2J
        self.e_T = e_T
        # self.efermi = efermi
        self.chemiPot = chemiPot
        if E_ref is None:
            self.E_ref = efermi
            log.info(f"Using efermi as E_ref in DeviceProperty: {self.E_ref}")
        else:
            self.E_ref = E_ref

        self.kpoint = None  # kpoint for cal_green_function
        self.newK_flag = None # whether the kpoint is new or not in cal_green_function
        self.newV_flag = None # whether the voltage is new or not in cal_green_function
    
    def set_leadLR(self, lead_L, lead_R):
        '''initialize the left and right lead in Device object
        
        Parameters
        ----------
        lead_L
            the  lead obeject corresponding to the left lead
        lead_R
            the lead object corresponding to the right lead
        mu
            the chemical potential of the device
        
        '''
        self.lead_L = lead_L
        self.lead_R = lead_R
      # self.mu = self.efermi - 0.5*(self.lead_L.voltage + self.lead_R.voltage) # temporarily for NanoTCAD


    def prepare_hamiltonian(self, kpoint, block_tridiagonal=True, Vbias=None):
        """Load k/bias-dependent H/S on the RGF device before sizing batches.

        Reuse resident blocks for unchanged k, potential and block layout.
        Context changes invalidate Green/eigenchannel state before loading.
        Commit cache labels and blocks together only after loading succeeds.
        This performs no energy-dependent Green-function allocations.
        """
        layout_changed = getattr(self, "block_tridiagonal", None) != block_tridiagonal
        candidate_kpoint = torch.as_tensor(
            kpoint, dtype=torch.float64, device="cpu").reshape(-1).clone()
        if candidate_kpoint.numel() != 3 or not torch.isfinite(candidate_kpoint).all():
            raise ValueError("RGF k-point must contain exactly three finite coordinates.")
        new_k = self.kpoint is None or not torch.equal(self.kpoint, candidate_kpoint)
        old_potential = getattr(self, "V", None)

        if Vbias is None:
            if os.path.exists(os.path.join(self.results_path, "POTENTIAL.pth")):
                candidate_potential = torch.load(os.path.join(self.results_path, "POTENTIAL.pth"))
            else:
                candidate_potential = torch.tensor(0., dtype=torch.float64)
        else:
            candidate_potential = Vbias

        assert torch.is_tensor(candidate_potential)
        candidate_potential = candidate_potential.to(self.rgf_device).clone()
        if not torch.isfinite(candidate_potential).all():
            raise ValueError("RGF device potential must contain only finite values.")
        new_v = (
            old_potential is None
            or old_potential.shape != candidate_potential.shape
            or not torch.equal(old_potential, candidate_potential)
        )

        if getattr(self, "_shared_hs_worker", False):
            if new_k or new_v or layout_changed:
                raise RuntimeError(
                    "RGF worker received an H/S context that was not synchronized "
                    "by the process pool."
                )
            if not all(hasattr(self, name) for name in ("hd", "sd", "hl", "hu", "sl", "su")):
                attachment = getattr(self, "_shared_hs_attachment", None)
                if attachment is None:
                    raise RuntimeError("RGF worker lost its shared H/S attachment.")
                self._set_shared_hs_views(attachment, attachment.descriptor)
            self.oldV = old_potential
            self.newK_flag = False
            self.newV_flag = False
            return

        if (not all(hasattr(self, name) for name in ("hd", "sd", "hl", "su", "sl", "hu"))
                or new_k or new_v or layout_changed):
            self.release_greenfuncs()
            prepared = self._load_hamiltonian(
                candidate_kpoint, candidate_potential, block_tridiagonal
            )
            (self.hd, self.sd, self.hl, self.su, self.sl, self.hu,
             self._orbital_mapping_snapshot) = prepared
            self.kpoint = candidate_kpoint
            self.V = candidate_potential
            self.block_tridiagonal = block_tridiagonal
        self.oldV = old_potential
        self.newK_flag = new_k
        self.newV_flag = new_v

    def install_shared_hs(self, descriptor):
        """Replace the current H/S mapping with a synchronized worker view."""
        from dpnegf.utils.rgf_shared import SharedHS

        self.release_greenfuncs()
        previous = getattr(self, "_shared_hs_attachment", None)
        if previous is not None:
            self._clear_hs_views()
            del self._shared_hs_attachment
            previous.close()
        attachment = SharedHS.attach(descriptor)
        try:
            self._set_shared_hs_views(attachment, descriptor)
        except BaseException:
            self._clear_hs_views()
            attachment.close()
            raise
        self._shared_hs_attachment = attachment
        self._shared_hs_worker = True

    def install_shared_hs_owner(self, shared):
        """Install the owner's views after publishing the current H/S blocks."""
        self.release_greenfuncs()
        self._shared_hs_owner = shared
        self._set_shared_hs_views(shared, shared.descriptor)

    def prepare_shared_hs_context(self, kpoint, block_tridiagonal, version):
        """Use a synchronized context without copying its potential per task."""
        attachment = getattr(self, "_shared_hs_attachment", None)
        if (not getattr(self, "_shared_hs_worker", False) or attachment is None
                or attachment.version != version):
            raise RuntimeError(
                f"RGF worker has no synchronized H/S version {version}."
            )

        context = attachment.descriptor["context"]
        candidate_kpoint = torch.as_tensor(
            kpoint, dtype=torch.float64, device="cpu").reshape(-1)
        synchronized_kpoint = torch.as_tensor(
            context["kpoint"], dtype=torch.float64, device="cpu").reshape(-1)
        if (candidate_kpoint.numel() != 3 or not torch.isfinite(candidate_kpoint).all()
                or not torch.equal(candidate_kpoint, synchronized_kpoint)
                or context["block_tridiagonal"] != block_tridiagonal):
            raise RuntimeError(
                f"RGF task does not match synchronized H/S version {version}."
            )

        if not all(hasattr(self, name) for name in ("hd", "sd", "hl", "hu", "sl", "su")):
            self._set_shared_hs_views(attachment, attachment.descriptor)
        self.oldV = self.V
        self.newK_flag = False
        self.newV_flag = False

    def _set_shared_hs_views(self, shared, descriptor):
        (self.hd, self.sd, self.hl, self.hu, self.sl, self.su) = shared.torch_views()
        context = descriptor["context"]
        self.kpoint = torch.as_tensor(
            context["kpoint"], dtype=torch.float64, device="cpu").clone()
        self.V = torch.as_tensor(
            context["potential"], device=self.rgf_device).clone()
        self.block_tridiagonal = context["block_tridiagonal"]
        self._orbital_mapping_snapshot = copy.deepcopy(
            descriptor.get("orbital_mapping"))
        self.oldV = None
        self.newK_flag = False
        self.newV_flag = False

    def _clear_hs_views(self):
        for name in ("hd", "sd", "hl", "hu", "sl", "su"):
            if hasattr(self, name):
                delattr(self, name)
        for name in ("kpoint", "V", "block_tridiagonal", "_orbital_mapping_snapshot"):
            if hasattr(self, name):
                delattr(self, name)

    def detach_shared_hs(self):
        """Detach a worker mapping after dropping all tensor views."""
        attachment = getattr(self, "_shared_hs_attachment", None)
        if attachment is None:
            return
        self.release_greenfuncs()
        self._clear_hs_views()
        del self._shared_hs_attachment
        self._shared_hs_worker = False
        attachment.close()

    def release_shared_hs_owner(self):
        """Restore private H/S tensors before the pool unlinks shared storage."""
        shared = getattr(self, "_shared_hs_owner", None)
        if shared is None:
            return
        self.release_greenfuncs()
        private_blocks = {
            name: [block.clone() for block in getattr(self, name)]
            for name in ("hd", "sd", "hl", "hu", "sl", "su")
        }
        for name, blocks in private_blocks.items():
            setattr(self, name, blocks)
        del self._shared_hs_owner

    def _load_hamiltonian(self, kpoint, potential, block_tridiagonal):
        """Stage all blocks and their provenance without changing device state."""
        parts = self.hamiltonian.get_hs_device(
            kpoint, potential, block_tridiagonal, device=self.rgf_device
        )
        hd, sd, hl, su, sl, hu = (
            [block.to(self.rgf_device) for block in blocks] for blocks in parts
        )
        from dpnegf.utils.orbital_mapping import validate_orbital_mapping
        getter = getattr(self.hamiltonian, "get_orbital_map", None)
        mapping = copy.deepcopy(
            getter() if getter is not None else validate_orbital_mapping(
                None, None, [block.shape[0] for block in hd], "unspecified"))
        return hd, sd, hl, su, sl, hu, mapping

    def cal_green_function(self, energy, kpoint, eta_device=0., block_tridiagonal=True, Vbias=None,
                           HS_inmem:bool=True, need_lesser:bool=False, need_greater:bool=False,
                           need_gr_lc:bool=False, gf_cal_mode:str="full", need_trans_eigs:bool=False,
                           shared_hs_version=None):
        ''' computes the Green's function for a given energy and k-point in device.

        the tags used here to identify different Green's functions follows the NEGF theory
        developed by Supriyo Datta in his book "Quantum Transport: Atom to Transistor".
        The detials are listed in dpnegf/negf/recursive_green_cal.py docstring.

        Parameters
        ----------
        energy
            the energy at which the Green's function is evaluated.
        kpoint
            the k-point in the Brillouin zone.
        eta_device
            a float that represents the broadening factor used in the calculation of the Green's function.
            It is used to avoid the divergence of the Green's function at the poles of the Hamiltonian.
        block_tridiagonal
            A boolean parameter that shows whether the Hamiltonian matrix is block tridiagonal or not.
            If set to True, the Hamiltonian matrix is assumed to have a block tridiagonal structure,
            which can lead to computational efficiency in certain cases.
        HS_inmem
            A boolean parameter that shows whether the Hamiltonian/overlap is stored in memory after finishing
            cal_green_function or not, which is important for large-scale calculations.
        need_lesser
            A boolean parameter that indicates whether the lesser Green's function is needed in the calculation.
            The lesser Green's function is used to calculate the electron density and current density.
        need_greater
            A boolean parameter that indicates whether the greater Green's function is needed in the calculation.
            The greater Green's function is used to calculate the hole density and phase-breaking scattering.
        need_gr_lc
            A boolean parameter that indicates whether the last column blocks of the retarded Green's function are needed.
        gf_cal_mode
            "full" or "transmission_only". If set to "full", all Green's functions are calculated.
            If set to "transmission_only", only the end-to-end retarded Green's function is calculated.
        '''
        # A failed replacement solve must not leave older Green/eigenchannel state usable.
        self.release_greenfuncs()
        assert len(np.array(kpoint).reshape(-1)) == 3
        energy = torch.as_tensor(energy, dtype=torch.complex128, device=self.rgf_device)
        if energy.ndim == 0:
            energy = energy.reshape(1)
        assert energy.ndim == 1, f"energy must be 0-d, scalar, or 1-D [B]; got shape {tuple(energy.shape)}"
        B = energy.shape[0]
        batched_mode = B > 1

        if shared_hs_version is None:
            self.prepare_hamiltonian(kpoint, block_tridiagonal, Vbias)
        else:
            self.prepare_shared_hs_context(kpoint, block_tridiagonal, shared_hs_version)

        tags = ["g_trans","gr_lc", \
               "grd", "grl", "gru", "gr_left", \
               "gnd", "gnl", "gnu", "gin_left", \
               "gpd", "gpl", "gpu", "gip_left"]

        seL = self.lead_L.se.to(self.rgf_device)
        seR = self.lead_R.se.to(self.rgf_device)
        if batched_mode:
            assert seL.ndim == 3 and seR.ndim == 3, f"In batched mode, the self-energy should have shape [B,n,n], but got {seL.shape} and {seR.shape}"
        else:
            assert seL.ndim == 2 and seR.ndim == 2, f"In non-batched mode, the self-energy should have shape [n,n], but got {seL.shape} and {seR.shape}"
           
        s01, s02 = self.hd[0].shape  # The shape of the first H block
        se01, se02 = seL.shape[-2], seL.shape[-1]   # last two dims work for [n,n] and [B,n,n]
        s11, s12 = self.hd[-1].shape
        se11, se12 = seR.shape[-2], seR.shape[-1]
        idx0, idy0 = min(s01, se01), min(s02, se02)
        idx1, idy1 = min(s11, se11), min(s12, se12)
        if block_tridiagonal:
            # Based on the block tridiagonal algorithm, the shape of the self-energy should be
            # equal to or lesser than the corresponding Hamiltonian block
            if se01 > s01 or se02 > s02:
                log.warning(f"The shape of left self-energy ({se01},{se02}) is larger than\
                             the first Hamiltonian block ({s01},{s02}).")
                raise ValueError("Left Lead Self Energy size is larger than the first Hamiltonian Block.")
            if se11 > s11 or se12 > s12:
                log.warning(f"The shape of right self-energy ({se11},{se12}) is larger than\
                             the last Hamiltonian block ({s11},{s12}).")
                raise ValueError("Right Lead Self Energy size is larger than the last Hamiltonian Block.")

        green_funcs = {}

        if need_lesser:
            # Fluctuation-Dissipation theorem; only build s_in when the lesser GF is consumed
            if batched_mode:
                fL = self.lead_L.fermi_dirac(energy + self.E_ref).reshape(B, 1, 1)
                fR = self.lead_R.fermi_dirac(energy + self.E_ref).reshape(B, 1, 1)
                seinL = 1j * (seL - seL.mH) * fL
                seinR = 1j * (seR - seR.mH) * fR
                s_in = _build_s_in_batched(self.hd, seinL, seinR, idx0, idy0, idx1, idy1)
            else:
                seinL = 1j*(seL-seL.conj().T) * self.lead_L.fermi_dirac(energy+self.E_ref).reshape(-1)
                seinR = 1j*(seR-seR.conj().T) * self.lead_R.fermi_dirac(energy+self.E_ref).reshape(-1)
                s_in = [torch.zeros(i.shape, dtype=torch.complex128, device=self.rgf_device) for i in self.hd]
                s_in[0][:idx0,:idy0] = s_in[0][:idx0,:idy0] + seinL[:idx0,:idy0]
                s_in[-1][-idx1:,-idy1:] = s_in[-1][-idx1:,-idy1:] + seinR[-idx1:,-idy1:]
        else:
            s_in = 0

        if need_trans_eigs:
            gf_cal_mode = "full"

        if gf_cal_mode == "transmission_only":
            if need_lesser or need_greater or need_gr_lc:
                raise ValueError(
                    "transmission_only mode does not support lesser,"
                    "greater, or last-column Green's functions."
                )
            green_funcs["g_trans"] = recursive_gf_transmission_only(
                energy, hl=self.hl, hd=self.hd, hu=self.hu,
                sd=self.sd, su=self.su, sl=self.sl,
                left_se=seL, right_se=seR, eta=eta_device, E_ref=self.E_ref
            )
        elif gf_cal_mode == "full":
            keep_gr_left = bool(need_lesser or need_greater or need_trans_eigs)
            ans = recursive_gf(energy, hl=self.hl, hd=self.hd, hu=self.hu,
                                sd=self.sd, su=self.su, sl=self.sl,
                                left_se=seL, right_se=seR, seP=None, s_in=s_in,
                                s_out=None, eta=eta_device, E_ref=self.E_ref,
                                need_lesser=need_lesser, need_greater=need_greater,
                                need_gr_lc=need_gr_lc, keep_gr_left=keep_gr_left)
            # green shape [[g_trans, grd, grl,...],[g_trans, ...]]
            for t in range(len(tags)):
                green_funcs[tags[t]] = ans[t]
        else:
            raise ValueError(f"Unknown gf_cal_mode {gf_cal_mode}. Must be 'full' or 'transmission_only'.")

        self.greenfuncs = green_funcs
        if need_trans_eigs:
            self._trans_eigs_state = {
                "orbital_mapping": copy.deepcopy(self._orbital_mapping_snapshot),
                "energies": energy.clone(), "eta": eta_device,
                "left_se": seL.clone(), "right_se": seR.clone(),
                "E_ref": self.E_ref.clone() if torch.is_tensor(self.E_ref) else self.E_ref,
                "kpoint": self.kpoint.clone(),
            }

        if not HS_inmem:
            del self.hd, self.sd, self.hl, self.su, self.sl, self.hu

        # self.green = update_temp_file(update_fn=fn, file_path=GFpath, ee=ee, tags=tags, info="Computing Green's Function")

    def cal_transmission_eigs(self, *, channels=False, **options):
        """Return one result per energy, reusing the current full-RGF blocks.

        Call cal_green_function(need_trans_eigs=True) first. Spectra are kept
        separate for every k/energy block; no spin or k weight is applied.
        """
        return list(self.iter_transmission_eigs(channels=channels, **options))

    def iter_transmission_eigs(self, *, channels=False, **options):
        """Yield one energy result at a time without retaining earlier results.

        Consumers should transfer/save and release each result before advancing.
        The RGF energy batch itself stays resident until release_greenfuncs().
        """
        from dpnegf.negf.trans_eigs import (
            TransportContext, transmission_eigenvalues, transmission_eigenchannels,
        )
        state = getattr(self, "_trans_eigs_state", None)
        if state is None or not hasattr(self, "hd"):
            raise RuntimeError("Compute full RGF with need_trans_eigs=True and HS_inmem=True first")
        energies, eta = state["energies"], state["eta"]
        se_l, se_r = state["left_se"], state["right_se"]
        batched = se_l.ndim == 3
        for i, energy in enumerate(energies):
            if state is not getattr(self, "_trans_eigs_state", None):
                raise RuntimeError("Green/H/S context changed; create a new transmission eigenchannel iterator")
            connected = [g[i] if batched else g for g in self.gr_left]
            context = TransportContext(
                energy=energy, hd=self.hd, sd=self.sd, hu=self.hu, hl=self.hl,
                su=self.su, sl=self.sl,
                left_se=se_l[i] if batched else se_l,
                right_se=se_r[i] if batched else se_r,
                eta_device=eta, E_ref=state["E_ref"], kpoint=state["kpoint"],
                eta_lead=getattr(self, "_trans_eigs_eta_lead", None),
                orbital_map=state["orbital_mapping"]["orbital_map"],
                orbital_map_known=state["orbital_mapping"]["status"] == "known",
                atom_norbs=state["orbital_mapping"].get("atom_norbs") if channels else None,
                gr_left=connected,
                g_trans=self.greenfuncs["g_trans"][i] if batched else self.greenfuncs["g_trans"],
            )
            function = transmission_eigenchannels if channels else transmission_eigenvalues
            result = function(context, **options)
            result["orbital_mapping"] = copy.deepcopy(state["orbital_mapping"])
            yield result
            del result

    def store_trans_eigs(self, kpoint, ik, out, *, trans_eigs_options=None,
                         out_trans_eigvals=False, out_trans_eigchannel=False,
                         eta_lead=None, energy_offset=0):
        """Save channels one energy at a time and append CPU records to ``out``.

        Channel files use this device's results_path. The caller supplies the
        output dictionary and energy offset so serial batches and parallel
        workers preserve the same file numbering without retaining channels.
        """
        options = dict(trans_eigs_options or {})
        if not out_trans_eigchannel:
            for key in ("n_channels", "channel_indices", "return_format"):
                options.pop(key, None)
        self._trans_eigs_eta_lead = eta_lead
        results = self.iter_transmission_eigs(
            channels=out_trans_eigchannel, **options)
        def cpu(value):
            if torch.is_tensor(value):
                # Own the storage, including scalar views into an energy batch.
                return value.detach().to(device="cpu", copy=True)
            if isinstance(value, dict):
                return {key: cpu(item) for key, item in value.items()}
            if isinstance(value, list):
                return [cpu(item) for item in value]
            return value
        for result in results:
            result = cpu(result)
            if out_trans_eigvals:
                values = {key: value for key, value in result.items()
                          if key not in ("coefficients", "mulliken_weights", "selected_indices", "tau_selected")}
                out.setdefault("trans_eigvals", {}).setdefault(str(kpoint), []).append(values)
            if out_trans_eigchannel:
                mapping = result.get("orbital_mapping", {"status": "unknown"})
                known = mapping["status"] == "known"
                result["orbital_atoms"] = (torch.repeat_interleave(
                    torch.arange(len(mapping["atom_norbs"])),
                    torch.tensor(mapping["atom_norbs"])) if known else None)
                result["orbital_atoms_order"] = "original" if known else None
                result["device_atom_start"] = mapping["device_id"][0] if known else None
                result["block_atom_map"] = torch.tensor(mapping["atom_map"]) if known else None
                records = out.setdefault("trans_eigchannel", {}).setdefault(str(kpoint), [])
                relative = os.path.join("trans_eigchannel", f"k{ik:06d}", f"e{energy_offset + len(records):08d}.pth")
                target = os.path.join(self.results_path, relative)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                torch.save(result, target + ".tmp")
                os.replace(target + ".tmp", target)
                records.append({"energy": result["energy"], "kpoint": result["kpoint"],
                                "path": relative})
            # Release coefficients before requesting the next energy from the iterator.
            del result

    def release_greenfuncs(self, empty_cache: bool=False):
        '''Drop the Green's-function dict so the underlying rgf_device storage
        can be freed before the next energy chunk. H/S blocks are kept resident
        (they are k,V-dependent, not energy-dependent). The runner is
        responsible for restoring scalar lead.se references before calling
        this, so any batched [B,n,n] copies become collectable too.
        
        CUDA caching is retained during the normal energy loop for allocator reusage.
        '''
        self.greenfuncs = 0
        self._trans_eigs_state = None
        if ( empty_cache and
            isinstance(self.rgf_device, torch.device) and 
            self.rgf_device.type == "cuda"
        ):
            torch.cuda.empty_cache()

    def _cal_current_(self, espacing):
        '''calculate the current based on the voltage difference 

        At this stage, this method only supports the calculation of the current in the 
        non-self-consistent field (nscf) calculation. 
        
        So this function is not used.
        
        Parameters
        ----------
        espacing
            the spacing between energy grid points. It is used to determine the number of grid points 
            in the energy range defined by `xl` and `xu`.
        
        '''
        v_L = self.lead_L.voltage
        v_R = self.lead_R.voltage

        # check the energy grid satisfied the requirement
        xl = min(v_L, v_R)-4*self.kBT
        xu = max(v_L, v_R)+4*self.kBT

        self.__CURRENT__ = simpson(y=(self.lead_L.fermi_dirac(self.ee+self.E_ref) 
                                    - self.lead_R.fermi_dirac(self.ee+self.E_ref)) * self.tc, x=self.ee)

    def _cal_current_nscf_(self, energy_grid, tc):
        '''calculates the non self consistent field (nscf) current.

        Parameters
        ----------
        ee
            unit energy grid points in NEGF calculation
        tc
            Transmission calculated at zero bias voltage
        
        Returns
        -------
        vv
            voltage range
        cc
            calculated current

        '''
        if abs(self.lead_L.efermi-self.lead_R.efermi)<5e-4:
            log.warning(msg="The Fermi energy of the left and right leads should be equal in nscf current calculation.")
        efermi = self.lead_L.efermi
        f = lambda x,mu: 1 / (1 + torch.exp((x - mu) / self.kBT))

        emin = energy_grid.min()
        emax = energy_grid.max()
        vmin = emin + 4*self.kBT
        vmax = emax - 4*self.kBT
        vm = 0.5 * (vmin+vmax)
        vmid = vm - vmin
        
        vv = torch.linspace(start=0., end=vmid, steps=int(vmid / 0.1)+1, dtype=torch.float64) * 2
        cc = []

        for dv in vv * 0.5:
            I = simpson(y=(f(energy_grid+efermi, efermi-vm+dv) 
                           -f(energy_grid+efermi, efermi-vm-dv)) * tc, x=energy_grid)
            cc.append(I)

        return vv, cc


    def _cal_tc_(self):
        '''calculate the transmission coefficient

        Returns
        -------
           tc is the transmission coefficient

        '''

        g_trans = self.g_trans
        batched = g_trans.ndim == 3
        tx, ty = g_trans.shape[-2], g_trans.shape[-1]
        gammaL_full = self.lead_L.gamma.to(self.rgf_device)
        gammaR_full = self.lead_R.gamma.to(self.rgf_device)
        lx = gammaL_full.shape[-2]
        rx = gammaR_full.shape[-2]
        x0 = min(lx, tx)
        x1 = min(rx, ty)

        gL_shape = (g_trans.shape[0], tx, tx) if batched else (tx, tx)
        gR_shape = (g_trans.shape[0], ty, ty) if batched else (ty, ty)
        gammaL = torch.zeros(size=gL_shape, dtype=self.cdtype, device=self.rgf_device)
        gammaR = torch.zeros(size=gR_shape, dtype=self.cdtype, device=self.rgf_device)
        if batched:
            gammaL[:, :x0, :x0] = gammaL[:, :x0, :x0] + gammaL_full[:, :x0, :x0]
            gammaR[:, -x1:, -x1:] = gammaR[:, -x1:, -x1:] + gammaR_full[:, -x1:, -x1:]
        else:
            gammaL[:x0, :x0] += gammaL_full[:x0, :x0]
            gammaR[-x1:, -x1:] += gammaR_full[-x1:, -x1:]

        tc = (gammaL @ g_trans @ gammaR @ g_trans.mH).diagonal(dim1=-2, dim2=-1).real.sum(-1)

        return tc
    
    def _cal_dos_(self):
        ''' calculates the density of states (DOS) using a given set of diagonal blocks.
        
        Returns
        -------
            DOS with spin multiplicity
        '''
        dos = 0
        #TODO: transfer cal_dos to static method for any k and energy
        # prepare_hamiltonian already loaded the current context. Only restore
        # blocks here when cal_green_function(HS_inmem=False) released them.
        if not all(hasattr(self, name) for name in ("hd", "sd", "hl", "su", "sl", "hu")):
            (self.hd, self.sd, self.hl, self.su, self.sl, self.hu,
             self._orbital_mapping_snapshot) = self._load_hamiltonian(
                self.kpoint, self.V, self.block_tridiagonal)

        for jj in range(len(self.grd)):
            if not self.block_tridiagonal or len(self.gru) == 0:
                temp = self.grd[jj] @ self.sd[jj] # taking each diagonal block with all energy e together
            else:
                if jj == 0:
                    temp = self.grd[jj] @ self.sd[jj] + self.gru[jj] @ self.sl[jj]
                elif jj == len(self.grd)-1:
                    temp = self.grd[jj] @ self.sd[jj] + self.grl[jj-1] @ self.su[jj-1]
                else:
                    temp = self.grd[jj] @ self.sd[jj] + self.grl[jj-1] @ self.su[jj-1] + self.gru[jj] @ self.sl[jj]
            dos -= temp.imag.diagonal(dim1=-2, dim2=-1).sum(-1) / pi
        return dos * 2

    def _cal_ldos_(self):
        ''' calculates the local density of states (LDOS) for a given Hamiltonian and k-point.
        
        Returns
        -------
            LDOS with spin multiplicity
        
        '''
        ldos = []
        # sd = self.hamiltonian.get_hs_device(kpoint=self.kpoint, V=self.V, block_tridiagonal=self.block_tridiagonal)[1]
        for jj in range(len(self.grd)):
            if not self.block_tridiagonal or len(self.gru) == 0:
                temp = self.grd[jj] @ self.sd[jj] # taking each diagonal block with all energy e together
            else:
                if jj == 0:
                    temp = self.grd[jj] @ self.sd[jj] + self.gru[jj] @ self.sl[jj]
                elif jj == len(self.grd)-1:
                    temp = self.grd[jj] @ self.sd[jj] + self.grl[jj-1] @ self.su[jj-1]
                else:
                    temp = self.grd[jj] @ self.sd[jj] + self.grl[jj-1] @ self.su[jj-1] + self.gru[jj] @ self.sl[jj]
            ldos.append(-temp.imag.diagonal(dim1=-2, dim2=-1) / pi) # [n_q] or [B, n_q]

        ldos = torch.cat(ldos, dim=-1).contiguous()

        norbs = [0]+self.norbs_per_atom
        accmap = np.cumsum(norbs)
        ldos = torch.stack([ldos[..., accmap[i]:accmap[i+1]].sum(-1) for i in range(len(accmap)-1)], dim=-1)

        # return ldos*2
        return ldos*2

    def _cal_local_current_(self):
        '''calculate the local current between different atoms

        At this stage, local current calculation only support non-block-triagonal format Hamiltonian

        Returns
        -------
            the local current

        '''
        # TODO(batched-energy): vectorize then batch — currently expects scalar-E gnd[0] (2-D).
        # current only support non-block-triagonal format
        v_L = self.lead_L.voltage
        v_R = self.lead_R.voltage

        # check the energy grid satisfied the requirement
        
        na = len(self.norbs_per_atom)
        local_current = torch.zeros(na, na, dtype=torch.float64, device=self.rgf_device)
        hd = self.hamiltonian.get_hs_device(
            kpoint=self.kpoint, V=self.V, block_tridiagonal=self.block_tridiagonal, device=self.rgf_device
            )[0][0]
        hd = hd.to(self.rgf_device)  # defensive .to(self.device) in case the block came back from a cached/legacy path on CPU.

        for i in range(na):
            for j in range(na):
                if i != j:
                    id = self.get_index(i)
                    jd = self.get_index(j)
                    ki = hd[id[0]:id[1], jd[0]:jd[1]] @ (1j*self.gnd[0][jd[0]:jd[1],id[0]:id[1]])
                    kj = hd[jd[0]:jd[1], id[0]:id[1]] @ (1j*self.gnd[0][id[0]:id[1],jd[0]:jd[1]])
                    local_current[i,j] = ki.real.diag().sum() - kj.real.diag().sum()
        
        return local_current.contiguous()
    
    def _cal_density_(self, dm_options):
        ''' calculate the density matrix
        
        Parameters
        ----------
        dm_options
            a dictionary that contains options for the `Ozaki` class. It is used  to initialize 
            an instance of the `Ozaki` class with the specified options. The `Ozaki` class is then
            used to calculate the density matrix
        
        Returns
        -------
            the variables DM_eq and DM_neq.
        
        '''
        dm = Ozaki(**dm_options)
        DM_eq, DM_neq = dm.integrate(deviceprop=self.rgf_device, kpoint=self.kpoint)

        return DM_eq, DM_neq
    
    # @property
    # def current_nscf(self):
    #     return self._cal_current_nscf_()


    @property
    def dos(self):
        return self._cal_dos_()
        
    @property
    def current(self):
        return self._cal_current_()
    
    @property
    def ldos(self):
        return self._cal_ldos_()

    @property
    def tc(self):
        return self._cal_tc_()
        
    @property
    def lcurrent(self):
        return self._cal_local_current_()


    @property
    def g_trans(self):
        return self.greenfuncs["g_trans"] # [n,n]
    @property
    def gr_lc(self): # last column of Gr
        return self.greenfuncs["gr_lc"]  
    @property
    def grd(self):
        return self.greenfuncs["grd"] # [[n,n]]
    
    @property
    def grl(self):
        return self.greenfuncs["grl"]
    
    @property
    def gru(self):
        return self.greenfuncs["gru"]
    
    @property
    def gr_left(self):
        return self.greenfuncs["gr_left"]
    
    @property
    def gnd(self):
        return self.greenfuncs["gnd"]
    
    @property
    def gnl(self):
        return self.greenfuncs["gnl"]
    
    @property
    def gnu(self):
        return self.greenfuncs["gnu"]
    
    @property
    def gin_left(self):
        return self.greenfuncs["gin_left"]
    
    @property
    def gpd(self):
        return self.greenfuncs["gpd"]
    
    @property
    def gpl(self):
        return self.greenfuncs["gpl"]
    
    @property
    def gpu(self):
        return self.greenfuncs["gpu"]
    
    @property
    def gip_left(self):
        return self.greenfuncs["gip_left"]
    
    @property
    def norbs_per_atom(self):
        return self.hamiltonian.device_norbs

    @property
    def positions(self):
        return self.structure.positions
    
    def get_index(self, iatom):
        '''returns the start and end indices of orbitals for a specific atom in a system.
        
        Parameters
        ----------
        iatom
            the index of the atom for which we want to calculate the start and end orbital indices.
        
        Returns
        -------
            a list containing the start and end orbital indices for a specific atom in a system.
        
        '''
        start = sum(self.norbs_per_atom[:iatom])
        end = start + self.norbs_per_atom[iatom]

        return [start, end]
    
    def get_index_block(self, iatom):
        pass
