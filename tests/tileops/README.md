# Testing TileLynx with TileOPs

## Whole-manifest fixed Op catalog

Run the commands below from the validation checkout. Install the candidate
wheel in a Linux environment with PyTorch, TileLang, CUDA and the dependencies
of the pinned TileOPs checkout. The [Docker guide](https://github.com/tile-ai/TileLynx/blob/main/docker/README.md)
provides an alternative for GPU hosts.

Use a clean, standalone TileOPs clone. Pick an available GPU and a fresh output
directory. Large MoE and MLA cases need additional GPU memory, host memory and
disk space for inputs, snapshots and reports.

```bash
git clone https://github.com/tile-ai/TileOPs.git ../tileops-fixed
git -C ../tileops-fixed checkout --detach 6ddcb0fa4eca5d422ab175df0fa7a5208f788453
ops=$(realpath ../tileops-fixed)
gpu=0
```

Start with a single workload. Omit `--case` to run all 213 fixed workloads.

```bash
python tests/tileops/repository.py --tileops "$ops" --gpu "$gpu" \
  --case abs-fp16 --accept --output artifacts/abs
python tests/tileops/repository.py --tileops "$ops" --gpu "$gpu" \
  --accept --output artifacts/repository-ops
```

Repeat `--case` for multiple IDs. `--jobs` defaults to one worker. Use up to four
only when resources permit. Exclusive-process GPUs require one worker.
`--timeout` sets the per-phase timeout in seconds. A larger case-specific
timeout takes precedence.

## Choose a workload

| File | What it fixes |
| --- | --- |
| [repository.json](cases/repository.json) | One workload per Op, input parameters, seed, source paths and hashes |
| [repository-observations.json](cases/repository-observations.json) | Programs, launches, signatures, source anchors, points and sample bindings |
| [kernel-entries.json](cases/kernel-entries.json) | Explicit source selections for operations requiring a particular kernel or output probe |

Generate a [searchable Markdown index](cases/repository.md) without a GPU.

```bash
python tests/tileops/catalog.py --output artifacts/catalog.md
```

Rows list registered kernel sources. A workload can execute code from a shared
factory or several source files. Check the corresponding plan for the actual
observation locations.

## Run the reviewed subset

Use `acceptance.py` to run existing plans directly. By default it selects the
12 catalog entries marked `reviewed_case` and reads their plans from the full
observation file. These cases use [explicit CPU references](scenarios/representative.py).
For example, the RMSNorm case checks a thread-local intermediate and the final
output. See [the RMSNorm reference](scenarios/rms_norm.py) for tolerances.

```bash
python tests/tileops/acceptance.py --tileops "$ops" --gpu "$gpu" \
  --output artifacts/reviewed
```

Add `--case add-broadcast-fp16` to select a single reviewed workload. To use
a different fixed suite, pass `--suite` and select IDs from that file.

```bash
python tests/tileops/acceptance.py --tileops "$ops" --gpu "$gpu" \
  --suite tests/tileops/cases/repository-observations.json \
  --case conv1dfwd --output artifacts/direct-conv1d
```

Direct runs skip observation planning. Use `repository.py --accept` for release
evidence so that each run also checks the catalog, source registration and plans.

## Read the results

Open `summary.json` for the selected and passed Op counts. Only a full selection
can establish whole-manifest coverage. `results.json` contains the status and
reference outcomes for each workload. The command exits nonzero if any selected
workload fails or has incomplete reference coverage.

| Status | Interpretation |
| --- | --- |
| `passed` | Sample checks and output references passed. Compared snapshots matched across runs. |
| `passed_with_variation` | The same checks passed, but snapshots differed between runs. The cause remains unresolved. |
| `reference_partial` | Only part of the output contract was checked. This case does not count as passed. |
| `planning_failed` | Inspect `cases/<id>/plan-result.json` for the plan field or discovery error. |
| `capture_failed` | Inspect per-file checks and logs under `cases/<id>/acceptance/`. |

For a repository run, `cases/<id>/fixed-case.json` holds the actual plan.
`cases/<id>/acceptance/` contains the fixture, discovery results and
`file-<n>/` directories with monitors, captures and reports. Direct runs place
the fixture and file directories immediately under `cases/<id>/`.

See [what the checks establish](../../docs/tileops-repository-validation.md)
and [how to collect release evidence](../../README.md#release-evidence).

## Conv1d thread coverage

After the full repository run above, use its Conv1d fixture to check all 128
source threads. For a targeted run, add `--case conv1dfwd` to the repository
command instead. The diagnostic removes the single-thread selector and checks
data records, end records, sampled bits and both output references.

```bash
CUDA_VISIBLE_DEVICES="$gpu" python tests/gpu/thread_domains.py \
  --fixture artifacts/repository-ops/cases/conv1dfwd/acceptance/case.json \
  --monitor artifacts/repository-ops/cases/conv1dfwd/acceptance/file-0/monitor.json \
  --output artifacts/conv1d-all-threads --timeout 180
```

## Uninstrumented repeatability diagnostic

If the baseline and instrumented snapshots differ, run the saved fixture twice
in separate processes with the original kernel. Choose a zero-based launch and
input argument with `--watch launch:input`. Repeat the flag to watch more inputs.

```bash
python tests/tileops/repeatability.py \
  --case artifacts/repository-ops/cases/gqadensebwd/acceptance/case.json \
  --output artifacts/gqadensebwd-repeatability --gpu "$gpu" --watch 2:0
```

Compare the watched inputs, final outputs and reference outcomes. A difference
between two uninstrumented executions shows that variation can occur without
device probes. Host snapshots introduce synchronization and can affect timing.

## Profile saved snapshots

Run this on the machine holding the captures. The profiler reads metadata and
file sizes, so it does not load tensors or rerun kernels.

```bash
python tests/tileops/profile_snapshots.py \
  --record artifacts/repository-ops/results.json \
  --output artifacts/snapshot-profile.json
```

The totals cover tensor snapshots. Keep linked snapshots read-only. Copying
without preserving hard links can increase disk usage.

## Explore new workloads

Omit `--accept` from `repository.py` to inspect plans without running acceptance.
For broader discovery, use the scanner with the GPU IDs available to you.

```bash
python tests/tileops/scan.py --tileops "$ops" --gpus "$gpu" \
  --output artifacts/tileops-scan
```

The scanner reports file coverage. Its default smoke mode chooses a small
declared workload for each implemented Op. Use `--workloads all` to investigate
other input and dtype combinations. Keep these results separate from the
fixed Op counts.
