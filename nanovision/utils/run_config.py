"""
YAML run configs for the training CLIs.

A config file holds CLI argument names and values, for example::

    # configs/vit/modern_muon.yaml
    recipe: modern
    optimizer: muon
    amp: true
    seed: 42
    checkpoint_dir: checkpoints/muon_s42

`--config FILE` loads those values as the parser's defaults, so anything also
given on the command line wins: ``--config modern_muon.yaml --seed 0`` reruns
the same experiment with another seed. Unknown keys are an error, so a typo in a
config fails loudly instead of being silently ignored.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of argument names to values")
    return data


def parse_with_config(
    parser: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Parse `argv`, using values from `--config FILE` as defaults."""
    parser.add_argument("--config", default=None,
                        help="YAML file of argument values; command-line flags override it")
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        values = load_yaml(pre.config)
        known = {a.dest: a for a in parser._actions}
        unknown = sorted(set(values) - set(known) - {"config"})
        if unknown:
            raise SystemExit(f"{pre.config}: unknown option(s): {', '.join(unknown)}")
        for key, val in values.items():
            action = known[key]
            if action.choices is not None and val not in action.choices:
                raise SystemExit(f"{pre.config}: {key}={val!r} not in {list(action.choices)}")
            if action.type is not None and val is not None:
                val = action.type(val)
            parser.set_defaults(**{key: val})
    return parser.parse_args(argv)
