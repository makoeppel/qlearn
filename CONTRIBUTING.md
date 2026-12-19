# How to Contribute

We'd love to accept your patches and contributions to qlearn.
There are just a few small guidelines you need to follow.

## Getting help and reporting bugs

Questions, bug reports and feature requests go to
[GitHub Issues](https://github.com/makoeppel/qlearn/issues).
For a bug, please include the qlearn, scikit-learn and Python versions, the versions of any adapter
packages involved (conifer, hgq2, qkeras-v3, hls4ml, Keras and `KERAS_BACKEND`), and a minimal example
that reproduces the problem. For a mismatch between the emulator and generated firmware, please also
include the `QConfig` and the output of `QModel.summary()`. Improvements to the documentation are just
as welcome as code.

## Development setup

```bash
git clone https://github.com/makoeppel/qlearn.git
cd qlearn
pip install -e ".[dev,automl]"
pre-commit install
```

The bit-exactness tests compile and simulate generated code, so install `gcc`/`g++` and
[GHDL](https://github.com/ghdl/ghdl) (`apt install ghdl` or `brew install ghdl`), and hls4ml for the
`ap_int.h` headers (or point `QLEARN_AP_INCLUDE` at a folder containing them). Without these tools the
corresponding tests are skipped, not failed, so check the skip summary:

```bash
pytest -rs
```

The adapter tests need their packages. hgq2 and qkeras-v3 must be installed in **separate**
environments (hgq2 ships its own `qkeras` package that replaces qkeras-v3):

```bash
pip install -e ".[dev,trees]"                      # conifer
pip install -e ".[dev,hgq2]"                       # HGQ2 + hls4ml
pip install -e ".[dev,qkeras]"                     # qkeras-v3 (separate environment)
```

Lint and format with Ruff (configuration in `pyproject.toml`; pre-commit runs both):

```bash
ruff check --fix .
ruff format .
```

Build the documentation:

```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs/source docs/build/html
```

## Pull Request

All submissions, including submissions by project members, require review.
We use GitHub pull requests for this purpose.
Consult [GitHub Help](https://docs.github.com/en/pull-requests) for more information on using pull requests.

1. In the pull request description, clearly document all changes made and the expected behavior.
2. If you are introducing new functionality, add at least one unit test under the `tests` folder and make sure it passes before you submit the pull request.
3. Similarly, if you are fixing a bug, add at least one unit test under the `tests` folder such that the main branch fails the test and your branch passes the test.
4. If you add a lowering rule, an IR op or a backend feature, add the new case to `tests/conftest.py` so that the bit-exactness tests cover it for every backend.
5. Run `ruff check` and `ruff format` on the files that you have edited.
6. If you add a supported model, update the support table in `README.md` and `docs/source/models.md`, and add an entry to `CHANGELOG.md`.
7. Submit the pull request to the [main](https://github.com/makoeppel/qlearn) branch.

## Code Reviews

We will review your contribution and, if any additional fixes or modifications are necessary, may provide feedback to guide you.
When accepted, your pull request will be merged to the repository.

## Use of AI tools

Usage of AI tools in development for qlearn is generally allowed. However, we require all contributors to adhere to the following guidelines:

- Contributed code must still be your own original work. It is your responsibility to make sure that the generated code is compatible with the [qlearn license](https://github.com/makoeppel/qlearn/blob/main/LICENSE) (Apache-2.0), these contributor guidelines, and that it doesn't violate the license of either the AI tool or any third-party license obligations.
- The AI tool name and version must be disclosed in the pull request description.
- Ensure you have reviewed and fully understand the generated code and be prepared to explain the reasoning behind it during review.
- AI coding agents tend to be very verbose. Please review generated code and especially comments and trim unnecessary clutter.
- Numbers, logs and test results quoted in a pull request or issue must come from runs you actually performed, not from tool output that was never executed.
- Do not spam the repository with issues and pull requests for problems that have no likelihood of appearing in real world applications.

Do not credit an AI tool as an author of a commit. Authorship carries copyright, which a tool cannot hold, and
such trailers distort contributor statistics. Some assistants add `Co-authored-by` trailers automatically;
remove them before opening the pull request. Disclosure belongs in the pull request description, where a
reviewer will read it.

Submissions that appear unreviewed or copied directly from an AI tool without proper understanding may be returned for revision or declined.

## Maintenance and governance

qlearn is maintained by Marius Snella Köppel (ETH Zurich). Pull requests and issues are reviewed and
triaged on a best-effort basis; we aim to respond within two weeks. Releases follow semantic versioning,
are tagged on GitHub, published to PyPI as `qlearn` and summarized in `CHANGELOG.md`.
