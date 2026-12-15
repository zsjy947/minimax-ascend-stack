"""H3 AV latent split/merge (NestedTensor <-> pure tensors). Helper nodes."""
import comfy.nested_tensor
from comfy_api.latest import ComfyExtension, io
from typing_extensions import override


def _is_av(s):
    return s is not None and getattr(s, "is_nested", False) and len(s.tensors) == 2


class H3SplitAVLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3SplitAVLatent",
            display_name="H3 Split AV Latent",
            category="latent/minimax",
            inputs=[io.AnyType.Input("av_latent", tooltip="MiniMax H3 nested AV latent.")],
            outputs=[
                io.AnyType.Output("video_latent", tooltip="24ch video tensor."),
                io.AnyType.Output("audio_latent", tooltip="32ch audio tensor."),
            ],
        )

    @classmethod
    def execute(cls, av_latent) -> io.NodeOutput:
        s = av_latent["samples"]
        if not _is_av(s):
            raise ValueError("expected H3 nested AV latent (video+audio NestedTensor)")
        video = dict(av_latent)
        video["samples"] = s.tensors[0]
        audio = dict(av_latent)
        audio["samples"] = s.tensors[1]
        return io.NodeOutput(video, audio)


class H3MergeAVLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MergeAVLatent",
            display_name="H3 Merge AV Latent",
            category="latent/minimax",
            inputs=[
                io.AnyType.Input("video_latent"),
                io.AnyType.Input("audio_latent"),
            ],
            outputs=[io.AnyType.Output("av_latent", tooltip="Nested AV latent.")],
        )

    @classmethod
    def execute(cls, video_latent, audio_latent) -> io.NodeOutput:
        out = dict(video_latent)
        out["samples"] = comfy.nested_tensor.NestedTensor(
            (video_latent["samples"], audio_latent["samples"]))
        return io.NodeOutput(out)


NODE_CLASS_MAPPINGS = {
    "H3SplitAVLatent": H3SplitAVLatent,
    "H3MergeAVLatent": H3MergeAVLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SplitAVLatent": "H3 Split AV Latent",
    "H3MergeAVLatent": "H3 Merge AV Latent",
}


class ZcodeH3LatentTools(ComfyExtension):
    @override
    async def get_node_list(self):
        return [H3SplitAVLatent, H3MergeAVLatent]


async def comfy_entrypoint():
    return ZcodeH3LatentTools()
