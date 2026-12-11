# Building torch-hailo docs

Sphinx sources for Getting Started, User Guide, and API Reference live in this folder.

## Prerequisites

- Python 3.10+
- This package importable on `PYTHONPATH` (editable install recommended), so autodoc can load `torch_hailo`
- Torch / torchao available in the same environment (API pages import the package)

From the repository root:

```bash
source /path/to/hailo_ai_sw_suite/hailo_venv/bin/activate
pip install -e .
```

## Install doc dependencies

```bash
pip install -r docsrc/requirements.txt
```

Or from this directory:

```bash
cd docsrc
pip install -r requirements.txt
```

## Build HTML

From the repository root:

```bash
sphinx-build -b html docsrc docsrc/_build/html
```

Or with the Makefile from this directory:

```bash
cd docsrc
make html
```

Output: `docsrc/_build/html/index.html` (or `_build/html/index.html` if you ran `make` inside `docsrc`).

Open it in a browser:

```bash
xdg-open docsrc/_build/html/index.html
```

## Clean

```bash
cd docsrc
make clean
```

`_build/` is gitignored and should not be committed.

## CI and GitHub Pages

[`.github/workflows/docs.yml`](../.github/workflows/docs.yml) builds this tree with `sphinx-build -W` (warnings are errors) on every push to `main` and every pull request that touches `docsrc/`, `src/torch_hailo/`, or the workflow. You can also run it manually from the Actions tab (`workflow_dispatch`). The Hailo SDK is not required; only PyTorch CPU wheels and autodoc imports are used.

The built site is attached to each run as the `github-pages` artifact. Download it from the run summary to browse the docs without building locally.

### Publishing to Pages

Deployment is opt-in because **GitHub Free does not support Pages for private repositories**. This repository is private, so the deploy job is skipped by default. To publish at https://keti-project-aura.github.io/torch_hailo/:

1. Make the repository public, or move the organization to a plan that supports private Pages.
2. Enable Pages with the workflow as its source:

   ```bash
   gh api -X POST repos/keti-project-aura/torch_hailo/pages -f build_type=workflow
   ```

3. Turn the deploy job on with a repository variable, then re-run the **docs** workflow:

   ```bash
   gh variable set PAGES_ENABLED --body true --repo keti-project-aura/torch_hailo
   ```
