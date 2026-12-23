#!/usr/bin/env python3
"""Ascend NPU launcher for unpatched upstream ComfyUI.

Fixes the method-name collision between torch_npu's monkey-patched
``nn.Module.to()`` (which calls ``self.cast_weight(device)``) and ComfyUI's
``comfy.ops`` layers (which define ``cast_weight(self, input_tensor)``).
"""

import os
import runpy
import sys


def _patch_torch_npu_module_to() -> None:
    import torch
    import torch_npu  # noqa: F401 - triggers torch_npu nn.Module monkey-patches

    npu_to = torch.nn.Module.to
    if not hasattr(torch.nn.Module, "cast_weight"):
        return

    # On Ascend 910B (allow_internal_format=False), torch_npu's recursive
    # nn.Module.cast_weight(device) is a legacy no-op, yet its recursive
    # sub_module.cast_weight(device) call collides with ComfyUI's
    # comfy.ops.CastWeightBiasOp.cast_weight(input_tensor).
    def _noop_cast_weight(self, device):
        return None

    torch.nn.Module.cast_weight = _noop_cast_weight

    def _safe_to(self, *args, **kwargs):
        if type(self).cast_weight is not _noop_cast_weight:
            had_inst = "cast_weight" in self.__dict__
            prev = self.__dict__.get("cast_weight")
            self.__dict__["cast_weight"] = _noop_cast_weight.__get__(self, type(self))
            try:
                return npu_to(self, *args, **kwargs)
            finally:
                if had_inst:
                    self.__dict__["cast_weight"] = prev
                else:
                    self.__dict__.pop("cast_weight", None)
        return npu_to(self, *args, **kwargs)

    torch.nn.Module.to = _safe_to


def main() -> None:
    _patch_torch_npu_module_to()
    comfy_main = os.path.abspath("main.py")
    sys.argv = [comfy_main, *sys.argv[1:]]
    sys.path.insert(0, os.path.dirname(comfy_main))
    runpy.run_path(comfy_main, run_name="__main__")


if __name__ == "__main__":
    main()
