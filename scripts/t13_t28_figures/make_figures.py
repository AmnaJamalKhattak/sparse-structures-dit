"""Draw every T13 and T28 figure, one model per figure, as PDF and 300 dpi PNG.

    python scripts/t13_t28_figures/make_figures.py [--data results] [--out figures] [--only t13|t28]

Inputs (see ``results/t13/PROVENANCE.md`` and ``results/t28/PROVENANCE.md``): the tables written by the
coordinate versus direction notebooks (T13) and by the register write, select and erase notebooks (T28) in
``register_interventions/``. No GPU and no model weights are needed.
"""
import argparse
from pathlib import Path

import figs_t13 as t13
import figs_t28 as t28

ROOT = Path(__file__).resolve().parents[2]
MODELS = (("flux", "FLUX.1-dev"), ("pixart", "PixArt-Sigma"))
T13 = [("removal", t13.removal), ("composition", t13.composition), ("normalization", t13.normalization), ("surface", t13.surface),
       ("attribution", t13.attribution), ("downstream", t13.downstream), ("destination", t13.destination), ("reach", t13.reach)]
T28 = [("lifecycle", t28.lifecycle), ("units", t28.units), ("necessity", t28.necessity), ("controls", t28.controls),
       ("reads", t28.reads), ("dose", t28.dose), ("transplants", t28.transplants), ("predictability", t28.predictability),
       ("exchange", t28.exchange), ("feedback", t28.feedback), ("sinks", t28.sinks)]


def main(outdir=ROOT / "figures", data=None, only=None):
    if data is not None:
        t13.DATA = t28.DATA = str(data)
    done = []
    for exp, jobs in (("t13", T13), ("t28", T28)):
        if only and exp != only:
            continue
        for key, model in MODELS:
            for i, (name, fn) in enumerate(jobs, 1):
                done.append(fn(outdir, "%s_%s_%02d_%s" % (exp, key, i, name), model))
    print("%d figures written to %s" % (len(done), outdir))
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "results", help="folder that holds t13/ and t28/")
    parser.add_argument("--out", type=Path, default=ROOT / "figures", help="output folder")
    parser.add_argument("--only", choices=("t13", "t28"), default=None, help="draw one experiment only")
    args = parser.parse_args()
    main(args.out, args.data, args.only)
