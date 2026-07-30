# Packaging Status: `pip install hexcore-llm`

## The naming situation (read this first)

**Plain `hexcore` is NOT available.** Verified by querying
`https://pypi.org/pypi/hexcore/json` during this session: it returned
an existing, unrelated package (a Spanish-language hexagonal-
architecture/DDD/CQRS web framework, nothing to do with LLM inference).
Publishing under the bare name `hexcore` is not possible.

**Chosen name: `hexcore-llm`.** Checked and confirmed available
(`https://pypi.org/pypi/hexcore-llm/json` → 404, i.e. unregistered) at
the time of this session. Other available alternatives that were also
checked, in case you prefer a different one: `hexcore-kv`,
`hexcore-inference`, `pyhexcore`, `hexcore-paged`, `hexcore-cache`,
`muhammadali-hexcore`, `hex-core-llm`, `hexcore-attention`.

**This does NOT change how you use the package in code.** The PyPI
*distribution* name (what you type after `pip install`) and the
importable *module* name (what you type after `import`) are
independent -- this is a normal, well-established pattern (e.g.
`pip install beautifulsoup4` gives you `import bs4`). So:

```bash
pip install hexcore-llm
```
```python
import hexcore
from hexcore.host import PagedKVCache
```

`import hexcore` was verified working, in an isolated venv, after
installing purely from a built `hexcore-llm` sdist tarball (see below).

## What was restructured, and why

The Python package used to live in a `python/` subdirectory, with
`setup.py` reaching **outside** its own directory via `../include` to
find the C++ headers. That works for local development (the whole repo
is on disk) but silently breaks for a real PyPI install: an sdist
tarball only contains what's declared in `MANIFEST.in`, and a
`../include` path has nothing to point at once the package is
extracted in isolation on someone else's machine.

**Fixed by:** moving `setup.py`, `pyproject.toml`, and `MANIFEST.in` to
the repo root, and the Python package itself from `python/hexcore` to
`hexcore/` (also at root) -- so `include/` and `src/` are proper
siblings, reachable by ordinary relative paths that survive being
packaged into a tarball.

## Proof this actually works (not just "should work")

This was verified end-to-end in this session, not assumed:

1. **Built a real sdist**: `python -m build --sdist` gives
   `hexcore_llm-0.22.0.tar.gz`. Inspected its contents -- confirmed
   every `.hpp`/`.cuh` header and `.cu`/`.cpp` source file needed to
   compile the extension is actually inside the tarball (this is what
   `MANIFEST.in` exists to guarantee; without it, setuptools' default
   rules only pick up `.py` files and the build would fail on a real
   user's machine with a confusing "header not found" error).
2. **Installed from ONLY that tarball**, in a brand-new virtualenv, in
   a directory with no other copy of the source anywhere on the path.
3. **Hid the original source checkout entirely** (renamed the
   directory) and ran a full functional test -- config validation,
   allocation, exception handling -- against just the installed
   package. It worked.
4. **Ran the full pytest suite (13 tests)** from a directory containing
   only the test files (not the source tree), against the installed
   package. 13/13 passed.

This is as close to "proven to work for a real end user" as is
possible without an actual PyPI account and upload.

## What's still needed for a REAL `pip install hexcore-llm` (i.e. actually publishing)

None of the following could be done from this sandbox (no PyPI
account, and even with one, actual publication is an action with
real-world consequences this environment shouldn't take unilaterally):

1. **A PyPI account**, and (strongly recommended over a long-lived
   password) a **trusted publisher** setup connecting a GitHub Actions
   workflow to PyPI, so releases are triggered by tagging a release in
   git rather than manually running `twine upload` with a saved token.
2. **Replace the placeholder URLs** in `setup.py` /
   `pyproject.toml` (`https://github.com/REPLACE-ME/hexcore`) with
   your real repository URL once one exists.
3. **Decide on `hexcore-llm` vs. one of the alternatives** above -- this
   is a one-time, hard-to-reverse decision (PyPI doesn't allow
   renaming a project after the fact, and a taken name can't be freed
   without going through PyPI's dispute process, which is not
   guaranteed to succeed for a generic word like "hexcore").
4. **Build platform wheels, not just an sdist.** What was tested here
   is a *source* install (compiles from source at install time, which
   requires the end user to have a working C++20 compiler). For a
   smooth `pip install hexcore-llm` that works on a machine WITHOUT a
   compiler installed, you also want prebuilt wheels -- typically via
   **`cibuildwheel`** in CI, producing `manylinux` wheels for Linux,
   plus macOS/Windows wheels if you want to support those platforms.
   This project's C++20 requirement and pybind11 dependency are both
   compatible with cibuildwheel; it hasn't been set up here because it
   requires actually running builds across multiple OS/architecture
   combinations, which this single Linux sandbox can't do.
5. **Decide what to do about the CUDA extension for real releases.**
   Right now `pip install hexcore-llm` installs ONLY the CPU-side
   `hexcore.host` (correct default -- the CUDA extension is unverified,
   see `hexcore/cuda/BUILD_AND_TEST.md`). Once the CUDA kernels are
   actually built and tested on real hardware, decide whether to (a)
   keep it as an opt-in extra (`pip install hexcore-llm[cuda]`,
   already wired up in `setup.py`) requiring a local CUDA toolkit at
   install time, or (b) ship separate prebuilt CUDA wheels (the
   approach PyTorch/vLLM/etc. use, which is significantly more CI
   infrastructure: multiple CUDA-toolkit-version builds, much larger
   wheel files, and a custom package index since PyPI itself has file
   size limits that CUDA wheels often exceed).
6. **A CHANGELOG and a real version-bump policy** before the first
   public release -- `0.22.0` was inherited from the internal "Phase
   2.2" naming and doesn't follow semantic versioning yet; decide on a
   scheme (e.g. start a public `0.1.0` instead, given the GPU code is
   still unverified) before publishing where others might depend on
   version numbers meaning something.
