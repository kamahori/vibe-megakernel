"""Generate a protected VibeSys task for one MegaBench case."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import sys
from pathlib import Path

from dataclasses import replace

from ..cases import load_regimes, select_cases
from ..harness.runner import CONTRACT_FILES
from .vibesys_case_evaluator import METRIC, RELATIVE_NOISE


TRUSTED = (*CONTRACT_FILES, "megabench/integrations/vibesys_case_evaluator.py")


GATE_QUEUE_ALLOWANCE_S = 4 * 3600  # queue room for gates that run through a launcher


def make_task(case_id: str, root: Path, benchmark_root: Path | None = None,
              regimes: Path | None = None, gate_launcher: tuple[str, ...] = ()) -> Path:
    """Write the task; *gate_launcher* (for example srun and its arguments)
    prefixes the accuracy and benchmark commands, so they run where it puts them."""
    case = select_cases("all", [case_id])[0]
    if regimes is not None:
        case = replace(case, regimes=load_regimes(regimes))
    if not case.ready:
        raise ValueError(f"case is not ready: {case_id}")
    root = root.resolve()
    trusted_root = (benchmark_root or root).resolve()
    task = root / ".vibesys" / "tasks" / case_id
    task.mkdir(parents=True, exist_ok=False)
    hashes = {name: hashlib.sha256((trusted_root / name).read_bytes()).hexdigest()
              for name in TRUSTED}
    checks = "\n".join(
        f"if hashlib.sha256((ROOT / {name!r}).read_bytes()).hexdigest() != {digest!r}:\n"
        f"    raise RuntimeError('trusted benchmark changed: {name}')"
        for name, digest in hashes.items())
    regimes_arg = ""
    if regimes is not None:
        # The regime set decides the score, so its hash is pinned like the trusted files.
        shutil.copyfile(regimes, task / "regimes.json")
        digest = hashlib.sha256((task / "regimes.json").read_bytes()).hexdigest()
        checks += (
            "\nREGIMES = Path(__file__).with_name('regimes.json')\n"
            f"if hashlib.sha256(REGIMES.read_bytes()).hexdigest() != {digest!r}:\n"
            "    raise RuntimeError('trusted regime set changed')")
        regimes_arg = ", regimes_path=REGIMES"
    (task / "evaluator.py").write_text(
        "from pathlib import Path\nimport hashlib\nimport sys\n"
        f"ROOT = Path({str(trusted_root)!r})\n"
        f"{checks}\n"
        "sys.path.insert(0, str(ROOT))\n"
        "from megabench.integrations.vibesys_case_evaluator import main\n"
        # Multi-GPU cases evaluate through torch.multiprocessing.spawn, whose
        # children re-run this file as __mp_main__; only the parent evaluates.
        "if __name__ == '__main__':\n"
        f"    raise SystemExit(main({case_id!r}, sys.argv[1:]{regimes_arg}))\n")
    python = trusted_root / ".venv/bin/python"
    if not python.is_file():
        python = Path(sys.executable)
    launcher = task / "evaluator.sh"
    launcher.write_text(
        "#!/bin/sh\nset -eu\n"
        "exec " + "".join(f"{shlex.quote(part)} " for part in gate_launcher)
        + f"{shlex.quote(str(python))} \"$(dirname \"$0\")/evaluator.py\" \"$@\"\n")
    launcher.chmod(0o755)
    # With a launcher (srun), a gate first waits in the Slurm queue, and VibeSys's timeout
    # counts that wait: on a full node the gate "times out" before it runs. The job's own
    # Slurm time limit stops a hung kernel; the VibeSys timeout only adds room for the queue.
    queue = GATE_QUEUE_ALLOWANCE_S if gate_launcher else 0
    command = lambda mode: json.dumps([
        f".vibesys/tasks/{case_id}/evaluator.sh", mode,
        "--submission", "submission.py",
    ])
    (task / "vibesys.input.toml").write_text(
        "version = 1\n\n[agent]\ndomain = \"kernel-writing\"\n\n"
        f"[accuracy]\ncommand = {command('accuracy')}\ntimeout_seconds = {1200 + queue}\n\n"
        f"[benchmark]\ncommand = {command('benchmark')}\ntimeout_seconds = {1800 + queue}\n\n"
        "[benchmark.result]\njson_argument = \"--output-json\"\n"
        f"metric = \"{METRIC}\"\n")
    # Without objectives.toml VibeSys maximizes the metric and compares it exactly.
    (task / "objectives.toml").write_text(
        "# Kernel step time from the trusted evaluator; lower is better.\n"
        f"[pareto]\nrelative_noise = {RELATIVE_NOISE}\n\n"
        f"[[objective]]\nname = \"{METRIC}\"\ndirection = \"min\"\n")
    brief = "TASK.md" if (root / "TASK.md").is_file() else "megabench/docs/AGENT_TASK.md"
    reference = ("reference/megabench/tasks" if (root / "reference").is_dir()
                 else "megabench/tasks")
    module = {"dense_step": "dense", "moe_step": "moe",
              "quant_step": "gemma", "spec_target_step": "eagle3",
              "gptoss_step": "gptoss", "hybrid_step": "hybrid",
              "vl_decode_step": "vision", "spec_full_iteration": "speculative",
              "distributed_step": "distributed", "deepseek_v32_step": "frontier",
              "glm52_step": "frontier", "kimi_k3_step": "kimi",
              "glm53_flash_step": "glm53", "kimi_k3_layer": "kimi_layer",
              "tts_frame_step": "csm", "vla_action_step": "pi05",
              "world_frame_step": "waypoint", "megamoe_layer": "megamoe",
              "wam_action_step": "flux3_action"}[case.family]
    neuron = (
        f"This case runs on one AWS Trainium2 chip as {case.gpus} ranks, one per logical NeuronCore "
        "(device `neuron:<rank>`, torch-neuronx's native backend). Each rank receives its shard of "
        "the inputs and returns its shard of the outputs, as `megabench/tasks/sharding.py` defines. "
        + "Each rank's complete step must be one NKI kernel call (a `torch_neuronx.nki_op` or `nki.jit` "
        "kernel) with no other device work: no eager PyTorch ops, `torch.compile` graphs or "
        "`torch.distributed` collectives on Neuron tensors. Do cross-core communication inside the "
        "kernel with `nki.collectives`. " if case.backend == "neuron" else "")
    (task / "OBJECTIVE.md").write_text(
        f"# One MegaBench case: {case_id}\n\n"
        f"Implement only `{case_id}`: {case.model}, {case.phase}, geometry "
        f"`{case.params}`. Read `{brief}` and `{reference}/{module}.py`, this case's "
        "PyTorch oracle. Edit only `submission.py` and candidate-owned helper "
        "files. Compute every required output from current inputs in at most "
        "one GPU kernel launch per rank, including communication; preserve all inputs. " + neuron +
        "Do not use prior candidate "
        "code or other checkouts. The evaluator checks only this assigned "
        "case against a protected benchmark outside this workspace.\n" +
        ("The case lists several regimes (see `regimes.json`): each shape is built "
         "and checked separately, the score is the weighted result over all of "
         "them, and the submission may specialize per regime.\n" if case.regimes else ""))
    return task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--regimes", type=Path)
    args = parser.parse_args()
    print(make_task(args.case, args.root, args.benchmark_root, args.regimes))


if __name__ == "__main__":
    main()
