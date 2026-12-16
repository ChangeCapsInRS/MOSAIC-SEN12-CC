"""Trains and evaluates the ablation and single-sensor models of the paper.

Registers the change encoders of this folder and runs ``train/train.py`` or
``test/eval.py`` with the remaining arguments. For training, ``--variant``
selects the input bands and the change encoder:

==========  =================================  ========  ===============
variant     paper row                          bands     change encoder
==========  =================================  ========  ===============
de_mbf      SAR & MS Joint Encoder (DE + MBF)  MS + SAR  ``de_mbf.py``
de_tgf      DE + TGF                           MS + SAR  ``de_tgf.py``
dime_mbf    DiME + MBF                         MS + SAR  ``dime_mbf.py``
ms_only     MS Only                            MS        ``de_mbf.py``
sar_only    SAR Only                           SAR       ``de_mbf.py``
==========  =================================  ========  ===============

All variants use the settings of the main model; MS Only and SAR Only stop
after at most 100 epochs and, when ``--grad_clip`` is set, also clip the
change encoder gradients, as in the original runs. Evaluation needs no
``--variant``: the checkpoint names its change encoder.

Examples:
    python experiments/run.py train --variant de_tgf --data_folder ./MOSAIC-SEN12-CC --prepared_folder ./prepared
    python experiments/run.py eval --checkpoint runs/<run>/best_checkpoint.pth --data_folder ./MOSAIC-SEN12-CC
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments import de_mbf, de_tgf, dime_mbf  # noqa: E402
from mosaic_cc.models import register_change_encoder  # noqa: E402

SCRIPTS = {"train": os.path.join("train", "train.py"), "eval": os.path.join("test", "eval.py")}
SINGLE_SENSOR_DEFAULTS = {"--epochs": "100", "--clip_encoder_feat": None}

#: Input bands, change encoder and default training arguments of each variant.
VARIANTS = {
    "de_mbf": ("ms_sar", "de_mbf", {}),
    "de_tgf": ("ms_sar", "de_tgf", {}),
    "dime_mbf": ("ms_sar", "dime_mbf", {}),
    "ms_only": ("ms", "de_mbf_single", SINGLE_SENSOR_DEFAULTS),
    "sar_only": ("sar", "de_mbf_single", SINGLE_SENSOR_DEFAULTS),
}


def _builder(module, **extra):
    """Returns a change encoder builder for ``module.MCCFormers_diff_as_Q``."""
    def build(feature_dim: int, dropout: float, encoded_image_size: int, n_heads: int, n_layers: int):
        return module.MCCFormers_diff_as_Q(feature_dim=feature_dim, dropout=dropout, h=encoded_image_size,
                                           w=encoded_image_size, d_model=512, n_head=n_heads, n_layers=n_layers,
                                           **extra)
    return build


def register_all() -> None:
    """Registers the change encoders of the ablation and single-sensor models."""
    register_change_encoder("de_mbf", _builder(de_mbf))
    register_change_encoder("de_mbf_single", _builder(de_mbf, single_projection=True))
    register_change_encoder("de_tgf", _builder(de_tgf))
    register_change_encoder("dime_mbf", _builder(dime_mbf))


def main() -> None:
    """Registers the encoders and runs the requested script."""
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        sys.exit(f"usage: run.py {{{','.join(SCRIPTS)}}} [--variant {{{','.join(VARIANTS)}}}] [script arguments]")
    command, args = sys.argv[1], sys.argv[2:]
    register_all()
    variant = None
    if "--variant" in args:
        i = args.index("--variant")
        variant = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    if command == "train":
        if variant not in VARIANTS:
            sys.exit(f"train needs --variant, one of: {', '.join(VARIANTS)}")
        modality, encoder, defaults = VARIANTS[variant]
        args += ["--modality", modality, "--change_encoder", encoder]
        for option, value in defaults.items():
            if option not in args:
                args += [option] if value is None else [option, value]
    script = os.path.join(ROOT, SCRIPTS[command])
    sys.argv = [script] + args
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
