import os
import logging
import json
import shutil
from typing import Optional
from pathlib import Path
from dpnegf.utils.loggers import set_log_handles
from dpnegf.utils.argcheck import normalize_run
from dpnegf.utils.tools import j_loader
from dpnegf.utils.tools import j_must_have





log = logging.getLogger(__name__)

def run(
        INPUT: str,
        init_model: str,
        structure: str,
        output: Optional[str],
        log_path: Optional[str],
        log_level: int = 20,
        **kwargs
        ):

    run_opt = {
        "init_model":init_model,
        "structure":structure,
        "log_path": log_path,
        "log_level": log_level,
    }

    input_data = j_loader(INPUT)
    explicit_atomic_data_options = input_data.get("AtomicData_options")
    jdata = normalize_run(input_data)
    if output is None:
        output = jdata.get("output", "./")
    task_options = j_must_have(jdata, "task_options")
    task = task_options["task"]
    wavefunction_only = task == "cal_bandgap" and task_options["cache_options"]["mode"] == "wavefunction_only"
    if wavefunction_only and output:
        # Check before opening the log or replacing the original run_config.json.
        from dpnegf.band.wavefunction import check_recovery_destination

        check_recovery_destination(task_options["cache_options"]["legacy_path"], Path(output) / "results")

    if output:
        Path(output).parent.mkdir(exist_ok=True, parents=True)
        Path(output).mkdir(exist_ok=True, parents=True)
        results_path = os.path.join(str(output), "results")
        Path(results_path).mkdir(exist_ok=True, parents=True)
        if not log_path:
            log_path = os.path.join(str(output), "log/log.txt")
        Path(log_path).parent.mkdir(exist_ok=True, parents=True)

        run_opt.update({
                        "output": str(Path(output).absolute()),
                        "results_path": str(Path(results_path).absolute()),
                        "log_path": str(Path(log_path).absolute())
                    })

    set_log_handles(log_level, Path(log_path) if log_path else None)

    if output:
        with open(os.path.join(str(output), "run_config.json"), "w") as fp:
            json.dump(jdata, fp, indent=4)

    use_gui = jdata.get("use_gui", False)
    task_options.update({"use_gui": use_gui})
    results_path = run_opt.get("results_path", None)

    in_common_options = {}
    if jdata.get("device", None):
        in_common_options.update({"device": jdata["device"]})

    if jdata.get("dtype", None):
        in_common_options.update({"dtype": jdata["dtype"]})

    if wavefunction_only and structure is None:
        run_opt["structure"] = jdata.get("structure")
    elif run_opt['structure'] is None:
        log.warning(msg="Warning! structure is not set in run option, read from input config file.")
        structure = j_must_have(jdata, "structure")
        run_opt.update({"structure":structure})

    struct_file = run_opt["structure"]

    if task == "cal_bandgap":
        from dpnegf.runner.band import BandGapCalculator

        calculator = BandGapCalculator(
            checkpoint=init_model,
            structure=struct_file,
            device=jdata.get("device") or "cpu",
            dtype=jdata.get("dtype"),
            pbc=jdata.get("pbc"),
            task_options=task_options,
            results_path=results_path,
            # Preserve None when the user omitted these values; the model then
            # supplies its own graph cutoffs instead of receiving schema defaults.
            AtomicData_options=explicit_atomic_data_options,
        )
        result = calculator.compute()
        log.info("cal_bandgap calculation successfully completed (%s).", result["gap_status"])
        return result

    elif task == "negf":
        from dpnegf.utils.precision import build_negf_model
        from dpnegf.runner.NEGF import NEGF

        model = build_negf_model(checkpoint=init_model, common_options=in_common_options)

        # try:
        #     from pyinstrument import Profiler
        # except ImportWarning:
        #     log.warning(msg="pyinstrument is not installed, no profiling will be done.")
        #     Profiler = None
        # if Profiler is not None:
        #     profiler = Profiler()
        #     profiler.start()
        
        negf = NEGF(
            model=model,
            AtomicData_options=jdata['AtomicData_options'],
            structure=structure,
            results_path=results_path,  
            device=jdata.get("device"),
            **task_options
            )
   
        negf.compute()
        log.info(msg='negf calculation successfully completed.')

        # if Profiler is not None:
        #     profiler.stop()
        #     with open(results_path+'/profile_report.html', 'w') as report_file:
        #         report_file.write(profiler.output_html())

    elif task == "tbtrans_negf":
        # Keep optional TBtrans dependencies and diagnostics out of ordinary
        # NEGF runs and out of spawned RGF workers re-importing the CLI.
        from dptb.nn.build import build_model
        from dpnegf.runner.tbtrans_init import TBTransInputSet, sisl_installed

        model = build_model(checkpoint=init_model, common_options=in_common_options)

        if not sisl_installed:
            raise RuntimeError(
                "sisl is required to generate TBtrans input; please install it first."
            )
        if shutil.which('tbtrans') is None:
            log.warning(
                "tbtrans is not in the Environment PATH; input files can be "
                "generated but TBtrans cannot be run."
            )
        basis_dict = json.load(open(init_model))['common_options']['basis']
        tbtrans_init = TBTransInputSet(
            model=model, 
            AtomicData_options=jdata['AtomicData_options'],
            structure=structure,
            basis_dict=basis_dict,
            results_path=results_path,
            **task_options)
        tbtrans_init.hamil_get_write(write_nc=True)
        log.info(msg='TBtrans input files are successfully generated.')
    else:
        raise ValueError(f"Unsupported task: {task!r}")

