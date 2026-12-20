"""Build a device-local TensorRT feature extractor, independent of the TGEF head."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from system.dinov3.encoder import DinoV3Encoder, sha256
from system.dinov3.runtime import read_manifest, resolve_manifest_asset

WEIGHTS = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"


class ClsGraph(nn.Module):
    """Fixed spatial size. Retain FP32 layer norms, residuals and final CLS."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("prefix", torch.cat((model.cls_token, model.storage_tokens), dim=1))
        sin, cos = model.rope_embed(H=14, W=14)
        for name, values, pad in (("sin", sin, 0.), ("cos", cos, 1.)):
            values = nn.functional.pad(values, (0, 0, self.prefix.size(1), 0), value=pad)
            self.register_buffer(name, values.half())
        model.patch_embed.half()
        for block in model.blocks:
            block.attn.half()
            block.mlp.half()
        self.eval()

    def rotate(self, x):
        return x * self.cos + torch.cat((-x[..., 32:], x[..., :32]), dim=-1) * self.sin

    def forward(self, images):
        batch = images.shape[0]
        patches = self.model.patch_embed(images.half()).reshape(batch, 196, 768)
        x = torch.cat((self.prefix.expand(batch, -1, -1), patches.float()), dim=1)
        tokens = 196 + self.prefix.size(1)
        for block in self.model.blocks:
            qkv = block.attn.qkv(block.norm1(x).half()).reshape(batch, tokens, 3, 12, 64)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            # Projection and MLP weights are FP16. Keep attention accumulation
            # and softmax explicit in FP32 to avoid drift after ONNX import.
            scores = (self.rotate(q).float() * 0.125) @ self.rotate(k).float().transpose(-1, -2)
            attn = (scores.softmax(dim=-1) @ v.float()).half()
            proj = block.attn.proj(attn.transpose(1, 2).reshape(batch, tokens, 768))
            x = x + block.ls1(proj.float())
            x = x + block.ls2(block.mlp(block.norm2(x).half()).float())
        norm = self.model.cls_norm if self.model.untie_cls_and_patch_norms else self.model.norm
        return norm(x[:, 0, :])


def export(manifest, path):
    data = read_manifest(manifest)
    if data['encoder_sha256'] != WEIGHTS or data.get('encoder_backend','pytorch') != 'pytorch':
        raise ValueError('Only the verified PyTorch ViT-B/16 encoder is supported')
    encoder = DinoV3Encoder(resolve_manifest_asset(manifest, data['encoder_weights']),
                            resolve_manifest_asset(manifest, data['encoder_code']), WEIGHTS, device='cpu')
    torch.set_num_threads(4)
    sample = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(60))
    with torch.no_grad():
        reference = encoder.model.forward_features(sample)['x_norm_clstoken']
        graph = ClsGraph(encoder.model)
        sim = nn.functional.cosine_similarity(graph(sample), reference)
        print('FP16 export vs reference cosine', sim.tolist(), flush=True)
        if not bool((sim > 0.995).all()):
            raise ValueError('FP16 export sanity check failed')
        torch.onnx.export(graph, sample, str(path), opset_version=17, dynamo=False,
                          input_names=['images'], output_names=['cls'],
                          dynamic_axes={'images': {0: 'batch'}, 'cls': {0: 'batch'}})
    return sample, reference


def validate_engine(manifest, output, sample, reference):
    """Check the optimized plan, not just the graph before conversion."""
    from system.dinov3.runtime import load_manifest_encoder
    encoder = load_manifest_encoder(manifest, read_manifest(manifest), device='cuda',
                                    model_acceleration='tensorrt_fp16', tensorrt_dir=output)
    if not encoder.use_fp16:
        raise RuntimeError('Expected a TensorRT TGEF encoder')
    got = torch.from_numpy(encoder.encode_preprocessed(sample))
    cosine = nn.functional.cosine_similarity(got, reference)
    print('TensorRT vs FP32 cosine', cosine.tolist())
    if not bool((cosine > 0.999).all()):
        raise ValueError('TensorRT engine failed feature parity check')


def build(path, dest, optimum, maximum):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    if (network.num_inputs != 1 or network.num_outputs != 1 or
            network.get_input(0).name != 'images' or network.get_output(0).name != 'cls'):
        raise ValueError('Invalid encoder graph')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    profile.set_shape('images', (1,3,224,224), (optimum,3,224,224), (maximum,3,224,224))
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError('Invalid optimization profile')
    print('Building TensorRT', trt.__version__, 'layers', network.num_layers, flush=True)
    t = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT could not build the feature extractor')
    engine = dest/'dinov3-fp16.engine'
    engine.write_bytes(bytes(plan))
    info = dict(schema=1, encoder_sha256=WEIGHTS, engine_sha256=sha256(engine),
                gpu=torch.cuda.get_device_name(), cc=list(torch.cuda.get_device_capability()),
                trt=trt.__version__, cuda=torch.version.cuda, optimal_batch=optimum,
                max_batch=maximum, build_seconds=time.perf_counter()-t)
    (dest/'encoder-info.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--opt',type=int,default=16)
    cli.add_argument('--max-batch',type=int,default=32)
    cli.add_argument('--runtime',type=Path)
    cli.add_argument('--export-only',action='store_true')
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if any((args.output/n).exists() for n in ['dinov3-fp16.engine','encoder-info.json']):
        raise FileExistsError('Use a fresh output directory')
    if not 1 <= args.opt <= args.max_batch <= 128:
        cli.error("Batch sizes must satisfy 1 <= opt <= max-batch <= 128")
    graph_path=args.output/'dinov3-fp16.onnx'
    sample, reference = export(args.manifest.resolve(),graph_path)
    if not args.export_only:
        if args.runtime:
            sys.path.insert(0,str(args.runtime.resolve()))
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            build(graph_path,Path(tmp),args.opt,args.max_batch)
            validate_engine(args.manifest.resolve(),Path(tmp),sample,reference)
            for name in ('dinov3-fp16.engine', 'encoder-info.json'):
                (Path(tmp)/name).replace(args.output/name)
