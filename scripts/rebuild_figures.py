"""Rebuild selected supplementary figures into a new output directory."""
import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.figures.registry import FAMILIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['all', *FAMILIES], default='all')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error('Output directory already exists')
    if ROOT in output.parents and ROOT / 'outputs' not in output.parents:
        parser.error('Use a separate output directory; publication figures are immutable')
    import matplotlib
    matplotlib.use('Agg')
    output.mkdir(parents=True)
    families = FAMILIES if args.family == 'all' else [args.family]
    for name in families:
        relative, labels = FAMILIES[name]
        module = importlib.import_module('src.figures.' + name)
        family_output = output / name
        family_output.mkdir()
        with matplotlib.rc_context():
            module.build(ROOT / relative, family_output)
        for stem, label in zip(module.FIGURES, labels):
            stem = stem[0] if isinstance(stem, tuple) else stem
            for ext in ('pdf', 'svg', 'png'):
                paths = list(family_output.rglob(stem + '.' + ext))
                if len(paths) != 1:
                    raise RuntimeError(f'Expected one output for {stem}.{ext}')
                if label:
                    paths[0].rename(output / ('Figure_' + label + '.' + ext))
        print(f'{name}: verified input tables; figures rebuilt', flush=True)


if __name__ == '__main__':
    main()
