## Contributing to this project

### Setting up for development

1. Clone the repository

    ```shell
    git clone git@github.com:seerbio/repo-name.git
    cd repo-name
    ```

    Alternatively, create a fork through GitHub and clone that repository.

2. Set up `pre-commit` hook (for code formatting):

    ```shell
    pip install pre-commit
    pre-commit install
    ```

    This will ensure all Python sources are consistently formatted whenever
    you commit to the repository.

### Developing changes

1. Create a branch

    ```shell
    git checkout main
    git pull --ff-only --tags origin main
    git checkout -b my-feature-branch main
    ```

2. Develop your changes. Commit often, with meaningful messages for each commit.
   Be sure to develop unit tests and ensure that all existing tests pass:

    ```shell
    pytest
    ```

3. Push changes back to the repository (or your fork).
4. Create a pull request through GitHub. Assign yourself to it and add appropriate
   reviewers.

### Releasing a version of this project's package

After changes are developed, reviewed, and merged, it's possible to create a
release automatically using GitHub.

1. Determine the appropriate [semantic version](https://semver.org/) for the
   new release. Check the GitHub repo's "Releases" section to see what the most
   recent release number is and consider the changes made.
2. Create a Release through the GitHub UI. Choose to create a new tag targeting
   the `main` branch and name it for the new version number, i.e. `v3.4.5`.
   Use the same string as the release title. Click "generate release notes" to
   automatically create a list of PRs since the last release.
3. After creating the release, the package will be automatically built and
   deployed with the new version number.

### Benchmarking inference

From the repository root, install the `dev` extra for benchmarks and the
`docs` extra for visualization. Pytest skips benchmarks by default.

```shell
python -m pytest -o addopts='' --benchmark-only --benchmark-save=solver-comparison
```

For memory measurements on Linux, use the saved JSON's filename stem for
the CSV. For example, if pytest saved `0011_solver-comparison.json`, run

```shell
python -m scripts.profile_memory .benchmarks/0011_solver-comparison-end-to-end-memory.csv
```

This separate command needs no timing data. It refuses to overwrite files.
For a quick check, append `--repeats 1 --sizes 1000`. The default is five
repeats of both solvers on real data, using `len` at 1k, 8k, 32k and 64k
precursors and the other three heuristics at the largest size.

Each solver and input combination starts in a fresh Python process for
each repeat. The first call is cold and the second reuses that process.
An external sampler measures the entire process tree, including Joblib
workers. The CSV records baseline (`rss0`, `pss0`) and sampled peak
(`rss`, `pss`) memory in MiB. Prefer PSS for comparisons across processes
because summed RSS counts shared pages repeatedly. Sampling can miss brief
peaks. The `elapsed` column is cumulative time since profiling began.

Open `docs/benchmark-viz.ipynb`, set `benchmark_path` and
`memory_path` relative to `docs/`, restart the kernel, run all cells and
save the outputs. With Pandoc installed, run `make -C docs html` to build
the documentation.
