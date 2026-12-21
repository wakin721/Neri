"""Five-view DINOv3 crop encoding and calibrated Part-Zoom fusion."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .experiment import row_zscore
from ..dino.preprocess import letterbox_image
from .partzoom_numpy import NumpyPartZoom5ChimeraNet, NumpySpatialPartLocalizer

SIDE = 224


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def __getattr__(name):
    if name in {"SpatialPartLocalizer", "PartZoom5ChimeraNet"}:
        from . import partzoom_torch

        return getattr(partzoom_torch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _l2_normalize_rows(values, eps=1e-12):
    x = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, np.float32(eps))).astype(np.float32, copy=False)


def _as_part_image(crop):
    if isinstance(crop, Image.Image):
        return crop.convert("RGB")
    return Image.fromarray(np.asarray(crop)).convert("RGB")


def _preprocess_part_nhwc(images, gate_version):
    if gate_version >= 2:
        pads = np.stack([np.asarray(letterbox_image(im, size=SIDE)) for im in images])
    else:
        pads = np.stack(
            [
                np.asarray(
                    ImageOps.pad(
                        im,
                        (SIDE, SIDE),
                        method=Image.Resampling.BICUBIC,
                        color=(124, 116, 104),
                    )
                )
                for im in images
            ]
        )
    pixels = pads.astype(np.float32) / np.float32(255.0)
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, None, None, :]
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, None, None, :]
    return np.ascontiguousarray((pixels - mean) / std, dtype=np.float32)


_PATCH_EDGES_LO = np.arange(14) * 16
_PATCH_EDGES_HI = np.arange(1, 15) * 16


def _analytical_valid_mask(orig_w: int, orig_h: int) -> np.ndarray:
    """Compute the exact 14x14 valid-patch mask matching PIL ImageOps.pad(..., NEAREST)."""
    x0, y0, x1, y1 = 0, 0, SIDE, SIDE
    im_ratio = orig_w / orig_h
    if im_ratio != 1.0:
        if im_ratio > 1.0:
            new_h = max(1, round(orig_h / orig_w * SIDE))
            if new_h != SIDE:
                y0 = round((SIDE - new_h) * 0.5)
                y1 = y0 + new_h
        else:
            new_w = max(1, round(orig_w / orig_h * SIDE))
            if new_w != SIDE:
                x0 = round((SIDE - new_w) * 0.5)
                x1 = x0 + new_w
    col_hits = np.maximum(0, np.minimum(_PATCH_EDGES_HI, x1) - np.maximum(_PATCH_EDGES_LO, x0))
    row_hits = np.maximum(0, np.minimum(_PATCH_EDGES_HI, y1) - np.maximum(_PATCH_EDGES_LO, y0))
    return (row_hits[:, None] * col_hits[None, :]) >= 128


def _extract_part_crops(images, probs, gate_version):
    zooms, visibility, sharp = [], [], []
    for im, prob in zip(images, probs):
        small_im = im.resize((80, 80))
        gray = np.asarray(small_im.convert("L"), np.float32)
        sharp_value = float(
            np.abs(np.diff(gray, axis=0)).mean()
            + np.abs(np.diff(gray, axis=1)).mean()
        )
        if gate_version >= 2:
            rgb_arr = np.asarray(small_im, np.float32)
            is_dark = (rgb_arr.mean() < 55.0) or (
                np.ptp(rgb_arr, axis=2).mean() < 6.0
            )
            sharp_value = (
                -max(sharp_value, 1e-4) if is_dark else max(sharp_value, 1e-4)
            )
        sharp.append(sharp_value)
        valid = _analytical_valid_mask(*im.size)
        p = np.asarray(prob, dtype=np.float32).reshape(14, 14, 6)
        row = [1.0]
        foreground = im
        for m, (region, threshold, expand) in enumerate(
            (
                (1 - p[:, :, 5], 0.4, 0.1),
                (p[:, :, 4], 0.3, 0.35),
                (p[:, :, 0], 0.35, 0.18),
                (p[:, :, 2] + p[:, :, 3], 0.28, 0.3),
            )
        ):
            box, value = prob_box_to_orig(
                region, valid, *im.size, threshold, expand
            )
            crop = im.crop(box) if box else foreground
            if m == 0:
                foreground = crop
            zooms.append(crop)
            row.append(float(value) if box else 0.0)
        visibility.append(row)
    return zooms, visibility, sharp

def prob_box_to_orig(prob_2d: np.ndarray, valid_2d: np.ndarray, orig_w: int, orig_h: int, thresh: float, expand: float):
    m = (prob_2d >= thresh) & valid_2d
    if m.sum() < 1:
        return None, 0.0
    ys, xs = np.where(m)
    conf = float(prob_2d[m].mean())
    x0_p, x1_p = xs.min() * 16.0, (xs.max() + 1) * 16.0
    y0_p, y1_p = ys.min() * 16.0, (ys.max() + 1) * 16.0
    scale = min(float(SIDE) / orig_w, float(SIDE) / orig_h)
    pad_x = (SIDE - orig_w * scale) / 2.0
    pad_y = (SIDE - orig_h * scale) / 2.0
    x0 = max(0.0, (x0_p - pad_x) / scale)
    x1 = min(float(orig_w), (x1_p - pad_x) / scale)
    y0 = max(0.0, (y0_p - pad_y) / scale)
    y1 = min(float(orig_h), (y1_p - pad_y) / scale)
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 6:
        return None, 0.0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side_b = max(bw, bh)
    hw = max(bw * (0.5 + expand), side_b * 0.45)
    hh = max(bh * (0.5 + expand), side_b * 0.45)
    bx0, by0 = max(0, int(round(cx - hw))), max(0, int(round(cy - hh)))
    bx1, by1 = min(orig_w, int(round(cx + hw))), min(orig_h, int(round(cy + hh)))
    if bx1 - bx0 < 8 or by1 - by0 < 8:
        return None, 0.0
    area_frac = float(m.sum()) / max(float(valid_2d.sum()), 1.0)
    vis = conf * min(1.0, (area_frac / 0.03) ** 0.5)
    return (bx0, by0, bx1, by1), vis

def co_support(left, left_vis, right, right_vis):
    shape = (len(left), len(right))
    num = np.zeros(shape, np.float32)
    den = np.zeros(shape, np.float32)
    weights = (.28, .24, .24, .14, .10)
    for view, weight in enumerate(weights):
        similarity = left[:, view] @ right[:, view].T
        if view:
            weight = weight * np.sqrt(np.maximum(left_vis[:, view, None], .05)
                                      * np.maximum(right_vis[None, :, view], .05))
        num += similarity * weight
        den += weight
    return num / den


def class_geometry(bank, vis, labels):
    # Only rows of the current class are needed for its leave-one-out reference.
    bases, centers, counts = [], [], []
    for c in np.unique(labels):
        x, v = bank[labels == c], vis[labels == c]
        centers.append(unit(x.mean(axis=0)))
        counts.append(len(x))
        if len(x) == 1:
            bases.append(.65)
            continue
        scores = co_support(x, v, x, v)
        np.fill_diagonal(scores, -2)
        k = min(2, len(x) - 1)
        bases.append(np.median(np.partition(scores, -k, axis=1)[:, -k:].mean(1)))
    frac = np.asarray(counts, np.float32) / (np.asarray(counts, np.float32) + 4)
    return frac * bases + (1 - frac) * np.median(bases), np.stack(centers)


def robust_scale(scores):
    center = np.median(scores, axis=0)
    return np.stack((center, np.maximum(1.4826 * np.median(np.abs(scores - center), axis=0), 1e-6)))


def standard(scores, scale):
    return (scores - scale[0]) / scale[1]


class PartZoomHead:
    def __init__(self, arrays, nets, device):
        self.a = arrays
        self.nets = nets
        self.device = device
        self.use_fp16 = False
        self.indices = [np.flatnonzero(arrays['bank_y'] == c) for c in range(len(arrays['classes']))]

    def geometry_scores(self, x, vis):
        a = self.a
        bank = a['bank_x']
        support = co_support(x, vis, bank, a['bank_v'])
        near = np.partition(support, -3, axis=1)[:, -3:].mean(1)
        local = []
        for ix in self.indices:
            k = min(2, len(ix))
            local.append(np.partition(support[:, ix], -k, axis=1)[:, -k:].mean(1))
        relative = -np.log(np.maximum(1 - np.stack(local, axis=1), 1e-4)
                           / np.maximum(1 - a['bases'], 1e-4))
        weights = np.maximum(vis, .05).copy()
        weights[:, :2] = 1
        weights *= np.array([.28, .24, .24, .14, .10])
        centers = np.einsum('nvd,cvd,nv->nc', x, a['centers'], weights, optimize=True) / weights.sum(1)[:, None]
        residual = np.zeros((len(x), 2), np.float32)
        for i, c in enumerate(centers.argmax(1)):
            ix = self.indices[c]
            whole = bank[ix, 0] @ x[i, 0]
            ref = np.sort(whole)[-3:].mean()
            for col, m in enumerate((2, 4)):
                mask = a['bank_v'][ix, m] > .35
                if vis[i, m] > .45 and mask.any():
                    scores = bank[ix[mask], m] @ x[i, m]
                    residual[i, col] = (vis[i, m] - .45) / .55 * (np.sort(scores)[-3:].mean() - ref)
        return np.column_stack((relative.max(1), near, centers.max(1), residual))

    def branches(self, x, vis, is_dark=None):
        x = unit(np.asarray(x, np.float32))
        a = self.a
        gv = int(a['gate_version']) if 'gate_version' in a else 1
        logits = np.zeros((len(x), len(self.indices)), np.float32)
        day_w = (.30, .25, .22, .13, .10)
        dark_w = (.40, .30, .08, .14, .08)
        dark_mask = None if (gv < 2 or is_dark is None) else np.asarray(is_dark, dtype=bool)
        for m, w in enumerate(day_w):
            whitened = unit((x[:,m]-a['means'][m]) @ a['white'][m])
            visibility = np.maximum(vis[:,m:m+1],.15) if m>=2 else 1.
            wm = np.where(dark_mask, dark_w[m], w)[:, None] if dark_mask is not None else w
            logits += wm * visibility * row_zscore(whitened @ a['coef'][m])
        learned, confidence = np.zeros_like(logits), np.zeros(len(x), np.float32)
        numpy_nets = [isinstance(net, NumpyPartZoom5ChimeraNet) for net in self.nets]
        if any(numpy_nets):
            if not all(numpy_nets):
                raise ValueError("Part-Zoom networks must use one runtime")
            for net in self.nets:
                scores, scale = net.infer(x, vis)
                learned += scores / len(self.nets)
                confidence += (scores.max(1) / scale) / len(self.nets)
        elif self.nets:
            import torch

            tensor = torch.as_tensor(x, device=self.device)
            visible = torch.as_tensor(vis, device=self.device)
            with torch.inference_mode():
                for net in self.nets:
                    with torch.autocast(
                        device_type=torch.device(self.device).type,
                        dtype=torch.float16,
                        enabled=self.use_fp16,
                    ):
                        _, embedding, _ = net.encode(tensor)
                        _, scores, _ = net.score(embedding, visible)
                    scores = scores.float()
                    learned += scores.cpu().numpy() / len(self.nets)
                    confidence += (
                        scores.max(1).values / net.scale.clamp(4, 32)
                    ).cpu().numpy() / len(self.nets)
        return .5*row_zscore(logits)+.5*row_zscore(learned), self.geometry_scores(x,vis), confidence

    def fusion_detailed(self, x, vis, old_logits, old_score, is_dark=None):
        a = self.a
        gv = int(a['gate_version']) if 'gate_version' in a else 1
        logits, features, conf = self.branches(x, vis, is_dark=is_dark)
        scales = a['scales']
        part = standard(features, a['geometry_scale']) @ np.array([.45, .30, .12, .09, .04])
        if gv < 2:
            hybrid = .65 * standard(part, scales[0]) + .35 * standard(conf, scales[1])
            fused = .5 * row_zscore(old_logits) + .5 * row_zscore(logits)
            s_unk = .5 * standard(old_score, scales[2]) + .5 * standard(hybrid, scales[3])
            agreed = np.ones(len(x), dtype=bool)
            return fused, s_unk, s_unk, agreed, logits
        hyb_w = a['hybrid_weights'] if 'hybrid_weights' in a else np.array([.60, .40])
        hybrid = float(hyb_w[0]) * standard(part, scales[0]) + float(hyb_w[1]) * standard(conf, scales[1])
        fw = a['fusion_weights'] if 'fusion_weights' in a else np.array([.35, .22])
        if is_dark is not None:
            wp = np.where(np.asarray(is_dark, dtype=bool), float(fw[1]), float(fw[0]))[:, None]
        else:
            wp = float(fw[0])
        fused = (1.0 - wp) * row_zscore(old_logits) + wp * row_zscore(logits)
        s_unk = .5 * standard(old_score, scales[2]) + .5 * standard(hybrid, scales[3])
        agreed = old_logits.argmax(1) == logits.argmax(1)
        req_agree = bool(int(a['require_agreement'])) if 'require_agreement' in a else True
        thr = float(a['threshold']) if 'threshold' in a else 0.0
        gate = np.where(agreed, s_unk, np.minimum(s_unk, thr - 1e-3) - 1.0) if req_agree else s_unk
        return fused, gate, s_unk, agreed, logits

    def fusion(self, x, vis, old_logits, old_score, is_dark=None):
        fused, gate, _, _, _ = self.fusion_detailed(x, vis, old_logits, old_score, is_dark=is_dark)
        return fused, gate


class PartZoom:
    def __init__(self, encoder, assets):
        self.encoder = encoder
        self.device = encoder.device
        with np.load(assets['constants'],allow_pickle=False) as data:
            arrays = dict(data)
        paths = {
            key: Path(assets[key])
            for key in ('localizer', 'network1', 'network2')
        }
        suffixes = {path.suffix.lower() for path in paths.values()}
        if suffixes == {'.npz'}:
            self._numpy_assets = True
            self.localizer = NumpySpatialPartLocalizer(paths['localizer'])
            nets = [
                NumpyPartZoom5ChimeraNet(paths[key])
                for key in ('network1', 'network2')
            ]
            if any(net.classes != len(arrays['classes']) for net in nets):
                raise ValueError("Part-Zoom network classes do not match constants")
        elif suffixes <= {'.pt', '.pth'}:
            self._numpy_assets = False
            import torch

            from . import partzoom_torch

            self.localizer = partzoom_torch.SpatialPartLocalizer().to(self.device).eval()
            self.localizer.load_state_dict(
                torch.load(paths['localizer'], map_location=self.device, weights_only=True)
            )
            nets = []
            for key in ('network1', 'network2'):
                net = partzoom_torch.PartZoom5ChimeraNet(len(arrays['classes'])).to(
                    self.device
                ).eval()
                net.load_state_dict(
                    torch.load(paths[key], map_location=self.device, weights_only=True)
                )
                nets.append(net)
        else:
            raise ValueError("Unsupported Part-Zoom asset formats")
        self.head = PartZoomHead(arrays,nets,self.device)

    def set_precision(self, use_fp16):
        if self._numpy_assets:
            self.head.use_fp16 = False
        else:
            self.head.use_fp16 = bool(
                use_fp16 and str(self.device).split(":", 1)[0] == "cuda"
            )

    def encode(self, crops):
        if hasattr(self.encoder, 'encode_with_patches') and hasattr(
            self.encoder, 'encode_nhwc'
        ):
            if not self._numpy_assets:
                raise ValueError("LiteRT Part-Zoom encoding requires .npz Part-Zoom assets")
            return self._encode_litert(crops)
        return self._encode_torch(crops)

    def _encode_torch(self, crops):
        import torch
        from torch.nn import functional as torch_F

        with torch.inference_mode(), torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.float16,
            enabled=self.head.use_fp16,
        ):
            return self._encode_torch_body(crops, torch, torch_F)

    def _encode_torch_body(self, crops, torch, torch_F):
        views, visible, sharp = [], [], []
        batch_size = max(1, min(self.encoder.batch_size, 16))
        gv = int(self.head.a['gate_version']) if 'gate_version' in self.head.a else 1
        for begin in range(0, len(crops), batch_size):
            images = [_as_part_image(im) for im in crops[begin:begin + batch_size]]

            def forward(batch):
                if gv >= 2:
                    pads = np.stack([np.asarray(letterbox_image(im, size=SIDE)) for im in batch])
                else:
                    pads = np.stack([np.asarray(ImageOps.pad(im,(SIDE,SIDE),method=Image.Resampling.BICUBIC,color=(124,116,104))) for im in batch])
                x = torch.from_numpy(pads).to(self.device).permute(0,3,1,2).float()/255
                x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
                return self.encoder.model.forward_features(x)

            features = forward(images)
            full = torch_F.normalize(
                features['x_norm_clstoken'].float()
            ).cpu().numpy()
            probs = self.localizer(
                torch_F.normalize(features['x_norm_patchtokens'].float(), dim=-1), 14
            ).float().softmax(-1).cpu().numpy()
            zooms, visibility, chunk_sharp = _extract_part_crops(images, probs, gv)
            sharp.extend(chunk_sharp)
            visible.extend(visibility)
            zoom_batch = max(1, int(getattr(self.encoder, "batch_size", 16) or 16))
            zoom = np.concatenate(
                [
                    torch_F.normalize(
                        forward(zooms[i:i + zoom_batch])['x_norm_clstoken'].float()
                    ).cpu().numpy()
                    for i in range(0, len(zooms), zoom_batch)
                ]
            ).reshape(len(images), 4, -1)
            views.append(np.concatenate((full[:, None], zoom), axis=1))
        return (
            np.concatenate(views),
            np.array(visible, np.float32),
            np.array(sharp, np.float32),
        )

    def _encode_litert(self, crops):
        views, visible, sharp = [], [], []
        batch_size = max(1, min(int(getattr(self.encoder, 'batch_size', 16)), 16))
        gv = int(self.head.a['gate_version']) if 'gate_version' in self.head.a else 1
        for begin in range(0, len(crops), batch_size):
            images = [_as_part_image(im) for im in crops[begin:begin + batch_size]]
            features = self.encoder.encode_with_patches(
                _preprocess_part_nhwc(images, gv)
            )
            if not isinstance(features, (tuple, list)) or len(features) != 2:
                raise ValueError("LiteRT DINOv3 encoder must return (CLS, patches)")
            full, patches = features
            full = np.asarray(full, dtype=np.float32)
            patches = np.asarray(patches, dtype=np.float32)
            if full.shape != (len(images), 768) or patches.shape != (
                len(images),
                196,
                768,
            ):
                raise ValueError(
                    "LiteRT DINOv3 encoder must return CLS [B,768] and patches [B,196,768]"
                )
            if not np.isfinite(full).all() or not np.isfinite(patches).all():
                raise ValueError(
                    "LiteRT DINOv3 encoder returned non-finite Part-Zoom features"
                )
            full = _l2_normalize_rows(full)
            probs = self.localizer.predict_proba(_l2_normalize_rows(patches))
            zooms, visibility, chunk_sharp = _extract_part_crops(images, probs, gv)
            sharp.extend(chunk_sharp)
            visible.extend(visibility)
            zoom_parts = []
            for start in range(0, len(zooms), 16):
                zoom_images = zooms[start:start + 16]
                zoom_features = np.asarray(
                    self.encoder.encode_nhwc(
                        _preprocess_part_nhwc(zoom_images, gv)
                    ),
                    dtype=np.float32,
                )
                if zoom_features.shape != (len(zoom_images), 768):
                    raise ValueError(
                        "LiteRT DINOv3 encoder must return CLS [B,768] for zoom crops"
                    )
                if not np.isfinite(zoom_features).all():
                    raise ValueError(
                        "LiteRT DINOv3 encoder returned non-finite zoom features"
                    )
                zoom_parts.append(_l2_normalize_rows(zoom_features))
            zoom = np.concatenate(zoom_parts, axis=0).reshape(len(images), 4, -1)
            views.append(np.concatenate((full[:, None], zoom), axis=1))
        return (
            np.concatenate(views),
            np.array(visible, np.float32),
            np.array(sharp, np.float32),
        )


    def apply(self, result, views, cameras, sequences, photo_links=None, *, evidence_weights=None):
        from .evidence import representative_rows

        x, vis, sharp = views
        if x.shape != (len(cameras),5,768) or vis.shape != x.shape[:2] or sharp.shape != (len(x),):
            raise ValueError("Part-Zoom feature rows do not match the crop sequence")
        groups = {}
        for i,key in enumerate(zip(cameras,sequences)):
            groups.setdefault(key,[]).append(i)
        indices, pooled, visible, old, scores, darks = [], [], [], [], [], []
        if "bank_sharp_median" in self.head.a:
            median = float(np.asarray(self.head.a["bank_sharp_median"]).reshape(-1)[0])
            if not math.isfinite(median) or median <= 0.0:
                raise ValueError("Invalid bank_sharp_median in Part-Zoom constants")
        else:
            sharp_abs = np.abs(sharp)
            median = float(np.median(sharp_abs)) + 1e-6
        for (_,track), rows in groups.items():
            indices.append(rows)
            take = representative_rows(rows, evidence_weights, sharp, median)
            pooled_x, pooled_v = pool_views(
                x[take],
                vis[take],
                sharp[take],
                median,
                None if evidence_weights is None else evidence_weights[take],
            )
            is_dark_seq = bool(np.mean(sharp[take] < 0) >= 0.5)
            previous_logits = result["fused_scores"][rows].mean(0)
            previous_score = result["known_score"][rows].mean()
            link = (photo_links or {}).get(track)
            if link:
                # One burst and one video trajectory each contribute one pooled observation.
                ix = link["indices"]
                photo_x, photo_v = pool_views(
                    x[ix],
                    vis[ix],
                    sharp[ix],
                    median,
                    None if evidence_weights is None else evidence_weights[ix],
                )
                pooled_x, pooled_v = pool_views(np.stack((pooled_x,photo_x)), np.stack((pooled_v,photo_v)),
                                                np.ones(2), 1.)
                is_dark_seq = is_dark_seq and bool(np.mean(sharp[ix] < 0) >= 0.5)
                previous_logits = .5 * (previous_logits + result["fused_scores"][ix].mean(0))
                previous_score = .5 * (previous_score + result["known_score"][ix].mean())
            pooled.append(pooled_x)
            visible.append(pooled_v)
            old.append(previous_logits)
            scores.append(previous_score)
            darks.append(is_dark_seq)
        logits = np.empty_like(result['fused_scores'])
        known = np.empty(len(x))
        threshold = float(self.head.a['threshold'])
        for i in range(0,len(indices),128):
            sl = slice(i,i+128)
            batch, gates = self.head.fusion(
                np.stack(pooled[sl]), np.stack(visible[sl]), np.stack(old[sl]), np.array(scores[sl]),
                is_dark=np.array(darks[sl], dtype=bool),
            )
            for rows,vector,gate in zip(indices[sl],batch,gates):
                logits[rows] = vector
                known[rows] = gate
        return dict(result, predictions=self.head.a['classes'][logits.argmax(1)], fused_scores=logits,
                    known_score=known, accepted=known>=threshold, threshold=threshold,
                    sequence_known_score=known,sequence_threshold=threshold,sequence_accepted=known>=threshold,
                    classification_scores=None,gate_mode='sequence')


def pool_views(x, vis, sharp, median, completeness=None):
    quality = .5 + .5 * np.clip(np.abs(sharp) / median,.25,2.5)
    if completeness is not None:
        quality = quality * np.asarray(completeness, dtype=quality.dtype)
    weights = vis ** 2
    weights[:,:2] = np.maximum(vis[:,:2],.25)
    weights *= quality[:,None]
    weights[:,weights.sum(0)<1e-8] = quality[:,None]
    return unit((weights[:,:,None]*x).sum(0)),vis.max(0)


def pack_views(x, vis, sharp):
    import base64
    packed = np.concatenate(
        (
            np.asarray(x)[1:].ravel(),
            np.asarray(vis).ravel(),
            np.asarray(sharp).ravel(),
        )
    ).astype('<f4')
    return base64.b64encode(packed.tobytes()).decode('ascii')


def restore_views(crops):
    import base64
    rows = np.stack([np.frombuffer(base64.b64decode(c.partzoom_data,validate=True),dtype='<f4') for c in crops])
    if rows.shape[1]!=4*768+6 or not np.isfinite(rows).all():
        raise ValueError("Invalid cached Part-Zoom features")
    return (np.concatenate((np.stack([c.raw_embedding for c in crops])[:,None],rows[:,:-6].reshape(-1,4,768)),axis=1),
            rows[:,-6:-1],rows[:,-1])
