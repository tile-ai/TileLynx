# Contributing to TileLynx

For a bug report, include a small reproducer, the monitor, expected and observed
behavior, Python and TileLang versions, and GPU model if applicable. Remove
private paths, code and tensor data before sharing reports.

Install a checkout with `python -m pip install -e .`. Keep patches focused, add
a regression test for changed behavior and run the [local checks](tests/README.md).
Include relevant [GPU results](docker/README.md) when changing capture or synchronization.

Keep generated reports, test results and large fixtures out of the source tree.
Submit extended test cases and reference data to the
[validation branch](https://github.com/tile-ai/TileLynx/tree/validation). Identify the matching
source and test revisions when a change spans both branches.
