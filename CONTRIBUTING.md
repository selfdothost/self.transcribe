# Contributing to self.transcribe

self.transcribe is a vendored GPLv3 fork of SYSTRAN's MIT-licensed
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (see
[`NOTICE`](NOTICE) for full provenance). As explained there, a GPLv3
combined work cannot be contributed back to an MIT upstream, so this fork
does not track or push to SYSTRAN's original repository — it lives and is
developed entirely on this GitLab project.

Contributions happen via merge requests here. Here are some pointers to
help you install the library for development and validate your changes
before submitting one.

## Install the library for development

We recommend installing the module in editable mode with the `dev` extra
requirements:

```bash
git clone <this project's GitLab URL>
cd self.transcribe/
pip install -e .[dev]
```

## Validate the changes before creating a merge request

1. Make sure the existing tests are still passing (and consider adding new tests as well!):

```bash
pytest tests/
```

2. Reformat and validate the code with the following tools:

```bash
black .
isort .
flake8 .
```

These steps are also run automatically in CI when you open the merge request.
