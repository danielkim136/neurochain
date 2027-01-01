# Contributing

Issues and pull requests are welcome. The most useful ones are:

- a measured neural amplifier below 1 µA, with its NEF and 1/f corner and a
  link to the paper;
- a wrong assumption, citation or equation;
- a result that does not reproduce. Include the command, the operating system
  and the tool versions.

## Set up

```bash
make setup       # environment and pre-commit hooks
make lint        # ruff, mypy, and a check that the tables match results/
make test-fast   # tests that need no dataset
```

`make reproduce-offline` is the full check CI runs. Tool versions are in
[docs/reproducing.md](docs/reproducing.md#4-tool-versions).

## Rules

1. **No hand-typed results.** Tables come from `results/*.json`. Change the
   code, rerun the unit, then run `make readme`. Do not edit between the
   `BEGIN` and `END` markers.
2. **No data in git.** Datasets arrive through `make data`, verified by SHA-256.
3. **Fixed seeds.** Anything random takes an explicit `seed`.
4. **Units in names.** Use `fs_hz`, `_uv` or `_lsb`, or state the unit in the
   docstring.
5. **Tests run without downloads.** Mark the exceptions with
   `@pytest.mark.data`.
6. **Report what fails.** A result that misses its target is published as a miss.

Contributions are accepted under the [MIT Licence](LICENSE).

Keep each pull request to one change, and say which numbers move and why.
