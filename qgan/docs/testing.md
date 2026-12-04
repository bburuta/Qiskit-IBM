# Tests

From the repository root, create a test environment:

```bash
python3.10 -m venv /tmp/qgan-baseline
source /tmp/qgan-baseline/bin/activate
python -m pip install -e "qgan[results,dev]"
python -m pytest qgan/tests -q
```

The `dev` extra pins pytest 7.4.4. Scientific package versions are pinned in
`pyproject.toml`; a full dependency lock is planned separately.

For headless plotting and isolated pytest plugins, use the optional runner:

```bash
bash qgan/scripts/test.sh
```

Select another interpreter with `QGAN_PYTHON=/path/to/python`. Extra pytest
options are forwarded, for example `bash qgan/scripts/test.sh -k encoding`.

## Results

The original baseline was **134 passed, 6 failed**. After the weight, batch,
and angle-readout fixes, the suite has **181 passing tests**.

The 4 December 2026 review also passed 30 short CPU training and checkpoint
reload checks across both implementations and all presets. Noisy runs used a
local depolarizing noise model; evaluation matched independent statevectors.

Tests cover local CPU simulation, checkpoint loading, batch evaluation, angle
round-trips, and physical-qubit mapping. GPU execution and a fresh installation
of the entire dependency stack have not been verified. The recorded runs used
Python 3.10.20, pytest 7.4.4, and the existing scientific environment.

The 47 warnings repeat the IBM fractional-translation plugin deprecation.
Address this with the dependency upgrade.

Re-evaluate historical results affected by the fixes; saved scores are unchanged.
