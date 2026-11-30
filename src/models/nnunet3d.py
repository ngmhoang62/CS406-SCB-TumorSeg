"""M1 PlainConvUNet with optional dual encoders and a training boundary head."""

from copy import deepcopy

import torch
import torch.nn as nn
from .cse3d import ChannelSE3D
from .metadata_conditioning import MetadataConcat3D, MetadataFiLM3D
from .global_context3d import GlobalContext3D


class SpatialFusion3D(nn.Module):
    """Learn two modality weights at each voxel, shared across feature channels."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Conv3d(2 * channels, 2, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, post1, subtraction):
        weights = self.gate(torch.cat([post1, subtraction], dim=1)).softmax(dim=1)
        return weights[:, 0:1] * post1 + weights[:, 1:2] * subtraction


class NNUNet3D(nn.Module):
    def __init__(self, in_channels=2, features=(32, 64, 128, 256, 320, 320),
                 encoder_fusion="concat", boundary_aux=False, cse_stage=None, cse_reduction=16, spec=None):
        super().__init__()
        from dynamic_network_architectures.architectures.unet import PlainConvUNet

        if encoder_fusion not in {"concat", "add", "gated"}:
            raise ValueError("encoder_fusion must be concat, add or gated")
        if encoder_fusion != "concat" and in_channels != 2:
            raise ValueError("Dual encoders require IP3 with Post1 and subtraction channels")
        self.encoder_fusion = encoder_fusion
        self.boundary_aux = boundary_aux
        stages = len(features)
        spec = spec or {}
        self.metadata_stage = spec.get("encoder_stage")
        self.conditioner = None
        if self.metadata_stage is not None:
            channels = features[self.metadata_stage]
            self.conditioner = (MetadataFiLM3D(channels, spec["hidden_dim"]) if spec["variant"] == "meta-film"
                                else MetadataConcat3D(channels))
        self.context = None
        self.context_stage = None
        if spec.get("variant") == "global-context":
            self.context_stage = spec["decoder_stage"]
            level = stages - 2 - self.context_stage
            self.local_stride = 2 ** level
            self.context = GlobalContext3D(features[level], spec["features"], spec["max_input_dim"])
        if spec.get("variant") == "cse":
            cse_stage, cse_reduction = spec["decoder_stage"], spec["reduction"]
        if cse_stage is not None and (isinstance(cse_stage, bool) or not isinstance(cse_stage, int)
                                      or not 0 <= cse_stage < stages - 1):
            raise ValueError("cse_stage must identify an existing decoder stage")
        self.cse_stage = cse_stage
        self.cse = (ChannelSE3D(int(features[-2 - cse_stage]), cse_reduction)
                    if cse_stage is not None else None)
        self.network = PlainConvUNet(
            input_channels=in_channels if encoder_fusion == "concat" else 1,
            n_stages=stages, features_per_stage=list(features),
            conv_op=nn.Conv3d, kernel_sizes=[(3, 3, 3)] * stages,
            strides=[(1, 1, 1)] + [(2, 2, 2)] * (stages - 1),
            n_conv_per_stage=2, num_classes=1, n_conv_per_stage_decoder=2,
            conv_bias=True, norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True}, dropout_op=None,
            nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 0.01, "inplace": True},
            deep_supervision=False,
        )
        self.network.apply(PlainConvUNet.initialize)
        self.subtraction_encoder = None
        self.fusions = nn.ModuleList()
        if encoder_fusion != "concat":
            self.subtraction_encoder = deepcopy(self.network.encoder)
            self.subtraction_encoder.apply(PlainConvUNet.initialize)
            if encoder_fusion == "gated":
                self.fusions.extend(SpatialFusion3D(channels) for channels in features)
        self.boundary_head = None
        if boundary_aux:
            self.boundary_head = nn.Conv3d(features[0], 1, kernel_size=1)
            self.boundary_head.apply(PlainConvUNet.initialize)

    @torch.no_grad()
    def gate_statistics(self, patch):
        if self.encoder_fusion != "gated":
            raise ValueError("Gate diagnostics require dual-gated")
        post = self.network.encoder(patch[:, :1])
        sub = self.subtraction_encoder(patch[:, 1:])
        result = []
        for level, (gate, p, s) in enumerate(zip(self.fusions, post, sub)):
            weights = gate.gate(torch.cat((p, s), dim=1)).float().softmax(dim=1)
            result.append({"level": level, "sub_mean": weights[:, 1].mean().item(),
                           "sub_std": weights[:, 1].std(unbiased=False).item(), "post_mean": weights[:, 0].mean().item(),
                           "post_std": weights[:, 0].std(unbiased=False).item(),
                           "entropy": -(weights * weights.clamp_min(1e-12).log()).sum(1).mean().item()})
        return result

    def encode_stages(self, x, metadata=None):
        skips = []
        for level, stage in enumerate(self.network.encoder.stages):
            x = stage(x)
            if level == self.metadata_stage:
                x = self.conditioner(x, metadata)
            skips.append(x)
        return skips

    def forward(self, x, subtype=None, *, metadata=None, context_features=None,
                patch_geometry=None, case_index=None):
        if self.conditioner is not None:
            return self.network.decoder(self.encode_stages(x, metadata))
        if self.encoder_fusion == "concat" and not self.boundary_aux and self.cse is None and self.context is None:
            return self.network(x)
        if self.subtraction_encoder is None:
            skips = self.network.encoder(x)
        else:
            if x.shape[1] != 2:
                raise ValueError("Dual encoders expect (B,2,D,H,W) in [Post1, subtraction] order")
            post1 = self.network.encoder(x[:, 0:1])
            subtraction = self.subtraction_encoder(x[:, 1:2])
            if self.encoder_fusion == "add":
                skips = [first + second for first, second in zip(post1, subtraction)]
            else:
                skips = [fusion(first, second) for fusion, first, second
                         in zip(self.fusions, post1, subtraction)]
        if not self.boundary_aux and self.cse is None and self.context is None:
            return self.network.decoder(skips)
        return self.decode_stages(skips, context_features, patch_geometry, case_index)

    def decode_stages(self, skips, context_features=None, patch_geometry=None, case_index=None):
        decoder = self.network.decoder
        # Reuse the official decoder blocks and expose the final feature map
        # to the auxiliary head, without storing per-forward state or hooks.
        features = skips[-1]
        for index, (upsample, stage, skip) in enumerate(zip(decoder.transpconvs, decoder.stages,
                                         reversed(skips[:-1]))):
            features = stage(torch.cat([upsample(features), skip], dim=1))
            if index == self.context_stage:
                if context_features is None or patch_geometry is None or case_index is None:
                    raise ValueError("Global context requires encoded cases and patch geometry")
                # Preserve patch ordering even for interleaved cases.
                sampled = [self.context.sample(*context_features[case], patch_geometry[i:i+1],
                                               features.shape[2:], self.local_stride)
                           for i, case in enumerate(case_index.tolist())]
                features = self.context.fuse(features, torch.cat(sampled))
            if index == self.cse_stage:
                features = self.cse(features)
        segmentation = decoder.seg_layers[-1](features)
        if self.training and self.boundary_aux:
            return {"seg": segmentation, "boundary": self.boundary_head(features)}
        return segmentation
