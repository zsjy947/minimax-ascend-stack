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


def _patch_cuda_shims_to_npu() -> None:
    """Redirect hardcoded .cuda() / autocast('cuda') in community custom nodes to NPU.

    Intentionally keeps ``torch.cuda.is_available() == False`` so ComfyUI core
    continues to detect and manage Ascend NPU natively.
    """
    import torch

    if torch.cuda.is_available():
        return

    def _to_npu_device(device):
        if device is None:
            return torch.device("npu")
        if isinstance(device, int):
            return torch.device(f"npu:{device}")
        if isinstance(device, torch.device):
            if device.type == "cuda":
                return torch.device("npu" if device.index is None else f"npu:{device.index}")
            return device
        if isinstance(device, str) and device.startswith("cuda"):
            return torch.device(device.replace("cuda", "npu", 1))
        return device

    def _tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        return self.to(_to_npu_device(device), non_blocking=non_blocking, memory_format=memory_format)

    def _module_cuda(self, device=None):
        return self.to(_to_npu_device(device))

    torch.Tensor.cuda = _tensor_cuda
    torch.nn.Module.cuda = _module_cuda

    orig_autocast_init = torch.amp.autocast.__init__

    def _safe_autocast_init(self, device_type, *args, **kwargs):
        if device_type == "cuda":
            device_type = "npu"
        return orig_autocast_init(self, device_type, *args, **kwargs)

    torch.amp.autocast.__init__ = _safe_autocast_init

    # PyTorch's fused C++ MHA fast-path (_transformer_encoder_layer_fwd) has no
    # Ascend NPU kernel and falls back to CPU FP32, crashing on BF16/FP16 NPU
    # models such as Synchformer. Disable it so standard NPU ops run natively.
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)


def main() -> None:
    _patch_torch_npu_module_to()
    _patch_cuda_shims_to_npu()
    comfy_main = os.path.abspath("main.py")
    sys.argv = [comfy_main, *sys.argv[1:]]
    sys.path.insert(0, os.path.dirname(comfy_main))
    runpy.run_path(comfy_main, run_name="__main__")


if __name__ == "__main__":
    main()
