# SPDX-License-Identifier: Apache-2.0 AND AGPL-3.0-only
# Adapted from https://github.com/CZUR-Developer/czur_doc/
# Includes Ultralytics-derived crop code (AGPL-3.0-only).
# See czurdoc_LICENSE and czurdoc_LICENSES/ for license texts.
"""CZUR crop + Stage1 inference. Input and output arrays use RGB order."""
from __future__ import annotations
import cv2
import numpy as np

def _sampling_remap(image, x, y, border):
    if max(*image.shape[:2], *x.shape) < 32767:
        return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=border, borderValue=0)
    return _sampling__remap_large(image, x, y, border)

def _sampling__remap_large(image, x, y, border):
    if border not in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101):
        raise ValueError('Unsupported border mode')
    (h, w) = image.shape[:2]
    (oh, ow) = x.shape
    out = np.empty((oh, ow, *image.shape[2:]), dtype=image.dtype)

    def read(ix, iy):
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        if border == cv2.BORDER_REFLECT_101:

            def reflect(v, size):
                period = max(1, 2 * size - 2)
                v = v % period
                return np.minimum(v, period - v) if size > 1 else np.zeros_like(v)
            (ix, iy) = (reflect(ix, w), reflect(iy, h))
        else:
            (ix, iy) = (np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1))
        value = image[iy, ix].astype(np.float32)
        if border == cv2.BORDER_CONSTANT:
            value = value * (valid[..., None] if image.ndim == 3 else valid)
        return value
    for top in range(0, oh, 128):
        bottom = min(oh, top + 128)
        for left in range(0, ow, 2048):
            right = min(ow, left + 2048)
            area = np.s_[top:bottom, left:right]
            qx = np.rint(x[area].astype(np.float64) * 32).astype(np.int64)
            qy = np.rint(y[area].astype(np.float64) * 32).astype(np.int64)
            (ix, iy) = (qx >> 5, qy >> 5)
            (fx, fy) = ((qx & 31).astype(np.float32) / 32, (qy & 31).astype(np.float32) / 32)
            if image.ndim == 3:
                (fx, fy) = (fx[..., None], fy[..., None])
            value = read(ix, iy) * ((1 - fx) * (1 - fy)) + read(ix + 1, iy) * (fx * (1 - fy)) + read(ix, iy + 1) * ((1 - fx) * fy) + read(ix + 1, iy + 1) * (fx * fy)
            if np.issubdtype(image.dtype, np.integer):
                bounds = np.iinfo(image.dtype)
                value = np.clip(np.floor(value + 0.5), bounds.min, bounds.max)
            out[area] = value.astype(image.dtype)
    return out
import math
import cv2
import numpy as np

def _crop_geometry_order_quad(points):
    q = np.asarray(points, np.float32).reshape(4, 2)
    center = ((q.min(0) + q.max(0)) * np.float32(0.5)).astype(np.float32)
    delta = (q - center).astype(np.float32)
    angles = [np.float32(math.atan2(float(y), float(x))) for (x, y) in delta]
    return q[sorted(range(4), key=lambda i: float(angles[i]))]

def _crop_geometry_crop_size(corners, average_sides=False, upscale=False):
    """Recovered getWidthHeight and getTargetPointsForPerspectiveTransform."""
    q = np.asarray(corners, np.float32).reshape(4, 2)
    d = np.sqrt(np.sum((q - np.roll(q, -1, axis=0)) ** 2, axis=1, dtype=np.float32))
    (top, right, bottom, left) = d
    ratio = np.float32(min(top, bottom) / min(left, right))
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('Degenerate page corners')
    if abs(top - bottom) > abs(left - right):
        width = int(max(top, bottom))
        height = int(float(np.float32(width) / ratio) + 0.5)
    else:
        height = int(max(left, right))
        width = int(float(np.float32(height) * ratio) + 0.5)
    width = (width + 3) // 4 * 4
    height = (height + 3) // 4 * 4
    if average_sides or width / max(top, bottom) > 2.5 or height / max(left, right) > 2.5:
        width = int(np.float32(top + bottom) * np.float32(0.5))
        height = int(np.float32(left + right) * np.float32(0.5))
    if upscale and max(width, height) < 3000:
        if width > height:
            height = int(height / width * 3000)
            width = 3000
        else:
            width = int(width / height * 3000)
            height = 3000
    if min(width, height) < 2:
        raise ValueError('Degenerate output dimensions ' + str((width, height)))
    return (width, height)

def _crop_geometry_perspective_sample(image, matrix, size):
    """Same FP64 inverse map and 1/32-pixel grid, with OpenCV's C++ sampler.

    Fixed maps retain the recovered rounding and REFLECT_101 border behavior;
    small row blocks bound temporary memory even for large source pages.
    """
    (w, h) = size
    (sh, sw) = image.shape[:2]
    inverse = np.linalg.inv(matrix)
    out = np.empty((h, w, 3), np.uint8)
    xx = np.arange(w, dtype=np.float64)[None, :]
    for start in range(0, h, 128):
        end = min(h, start + 128)
        yy = np.arange(start, end, dtype=np.float64)[:, None]
        denominator = inverse[2, 0] * xx + inverse[2, 1] * yy + inverse[2, 2]
        factor = np.divide(32.0, denominator, out=np.zeros_like(denominator), where=denominator != 0)
        ix = np.rint((inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]) * factor).astype(np.int64)
        iy = np.rint((inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]) * factor).astype(np.int64)
        if max(sh, sw, h, w) >= 32767:
            out[start:end] = _sampling_remap(image, ix.astype(np.float32) / 32, iy.astype(np.float32) / 32, cv2.BORDER_REFLECT_101)
            continue
        coordinates = np.empty((end - start, w, 2), np.int16)
        coordinates[:, :, 0] = (ix >> 5) % max(1, 2 * sw - 2)
        coordinates[:, :, 1] = (iy >> 5) % max(1, 2 * sh - 2)
        fractions = (((iy & 31) << 5) + (ix & 31)).astype(np.uint16)
        cv2.remap(image, coordinates, fractions, cv2.INTER_LINEAR, dst=out[start:end], borderMode=cv2.BORDER_REFLECT_101)
    return out
import cv2
import numpy as np
import torch
from torch.nn import functional as F
FILL_MODES = ('white', 'shadow', 'replicate', 'black')

def _geometry_expanded_uv(uv, size, blur=True):
    """Upsample displacement, retaining pixel-center identity and extrapolation."""
    from torch.nn import functional as F
    uv = torch.as_tensor(uv, dtype=torch.float32)
    if uv.ndim != 3 or uv.shape[-1] != 2 or (not torch.isfinite(uv).all()):
        raise ValueError('Expected finite HxWx2 UV')

    def base(hw):
        (h, w) = hw
        (y, x) = torch.meshgrid((torch.arange(h) + 0.5) * 2 / h - 1, (torch.arange(w) + 0.5) * 2 / w - 1, indexing='ij')
        return torch.stack((x, y), -1)
    delta = (uv - base(uv.shape[:2])).permute(2, 0, 1)[None]
    if blur:
        k = torch.tensor([1.0, 2.0, 1.0])
        k = k[:, None] * k[None, :] / 16
        delta = F.conv2d(F.pad(delta, (1, 1, 1, 1), mode='replicate'), k[None, None].expand(2, 1, 3, 3), groups=2)
    return (base(size) + F.interpolate(delta, size, mode='bilinear', align_corners=False)[0].permute(1, 2, 0)).numpy()

def _geometry_project_grid(grid, crop_hw, inverse):
    """Map an already expanded UV field to original pixels (never clamp crop UV)."""
    (h, w) = crop_hw
    x = (grid[..., 0].astype(np.float64) + 1) * w / 2 - 0.5
    y = (grid[..., 1].astype(np.float64) + 1) * h / 2 - 0.5
    inverse = np.asarray(inverse, np.float64)
    z = inverse[2, 0] * x + inverse[2, 1] * y + inverse[2, 2]
    if not np.isfinite(z).all() or (np.abs(z) < 1e-08).any():
        raise ValueError('Degenerate projective UV sampling coordinates')
    xy = np.stack([(inverse[i, 0] * x + inverse[i, 1] * y + inverse[i, 2]) / z for i in (0, 1)], -1)
    if not np.isfinite(xy).all() or (np.abs(xy) > 10000000.0).any():
        raise ValueError('Invalid or extreme source sampling coordinates')
    return xy.astype(np.float32)

def _geometry_source_outside(xy, hw):
    (h, w) = hw
    tolerance = max(h, w) * 2e-07
    return (xy[..., 0] < -tolerance) | (xy[..., 0] > w - 1 + tolerance) | (xy[..., 1] < -tolerance) | (xy[..., 1] > h - 1 + tolerance)

def _geometry_warp_head(head, grid, border):
    """Head is HWC or HW at crop512 coordinates; grid is normalized output->crop."""
    (h, w) = head.shape[:2]
    x = ((grid[..., 0] + 1) * w / 2 - 0.5).astype(np.float32)
    y = ((grid[..., 1] + 1) * h / 2 - 0.5).astype(np.float32)
    return _sampling_remap(head.astype(np.float32), x, y, border)

def _geometry_rectify_heads(source_rgb, uv, shadow, finger, crop_hw, size, inverse, *, blur=True, dewarp=True, fill='white'):
    """Sample full original once; warp heads consistently; fill genuine source OOB.

    Full-resolution visibility is determined AFTER UV expansion and inverse H.
    Head RGB is in0..1. Finger probabilities outside the crop are zero.
    """
    if fill not in FILL_MODES:
        raise ValueError(f'fill must be one of {FILL_MODES}')
    if dewarp:
        low = _geometry_expanded_uv(uv, (512, 512), blur)
        grid = _geometry_expanded_uv(uv, size, blur)
        xy = _geometry_project_grid(grid, crop_hw, inverse)
        sw = _geometry_warp_head(shadow, low, cv2.BORDER_REPLICATE)
        fw = _geometry_warp_head(finger, low, cv2.BORDER_CONSTANT).clip(0, 1)
    else:
        (h, w) = size
        (y, x) = np.mgrid[:h, :w]
        grid = np.stack([(x + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1], -1).astype(np.float32)
        xy = _geometry_project_grid(grid, crop_hw, inverse)
        sw = shadow
        fw = finger
    (h, w) = size
    illumination = cv2.resize(sw, (w, h), interpolation=cv2.INTER_LINEAR).clip(0.001, 1)
    outside = _geometry_source_outside(xy, source_rgb.shape[:2])
    raw = _sampling_remap(source_rgb.astype(np.float32), xy[..., 0], xy[..., 1], cv2.BORDER_CONSTANT)
    if fill == 'replicate':
        filled = _sampling_remap(source_rgb.astype(np.float32), xy[..., 0], xy[..., 1], cv2.BORDER_REPLICATE)
    else:
        replacement = {'white': 1.0, 'black': 0.0, 'shadow': illumination}[fill]
        filled = np.where(outside[..., None], replacement, raw)
    return dict(xy=xy, raw=raw, filled=filled, shadow_warped=sw, shadow_full=illumination, finger_warped=fw, finger_full=cv2.resize(fw, (w, h), interpolation=cv2.INTER_LINEAR).clip(0, 1), outside=outside, deshadow=filled / illumination)
import numpy as np
import cv2

def _detection_detect_quad(model, image, device):
    """Return (confidence, quad); an empty box result uses the full image.

    None confidence marks the fallback, never a model detection score.
    Results with boxes but no reliable quad still return None for policy handling.
    """
    result = model.predict(source=image, imgsz=960, rect=True, conf=0.25, iou=0.7, max_det=300, device=str(device), verbose=False)[0]
    (h, w) = image.shape[:2]
    if result.boxes is None or len(result.boxes) == 0:
        return (None, _detection_full_image_quad(image))
    candidates = []
    if result.keypoints is not None and result.boxes is not None:
        for (points, score) in zip(result.keypoints.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            q = points[:4, :2].astype(np.float32)
            if q.shape != (4, 2) or not np.isfinite(q).all() or score < 0.5:
                continue
            if not cv2.isContourConvex(q) or cv2.contourArea(q) < w * h * 0.02:
                continue
            if q[:, 0].min() < -0.25 * w or q[:, 0].max() > 1.25 * w or q[:, 1].min() < -0.25 * h or (q[:, 1].max() > 1.25 * h):
                continue
            candidates.append((float(score), q))
    return max(candidates, key=lambda pair: pair[0]) if candidates else None

def _detection_full_image_quad(image):
    (h, w) = image.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
import math
import copy
import torch
from torch import nn
from torch.nn import functional as F
TORCH_1_10 = True

def _models_yolo_blocks_fuse_conv_and_bn(conv, bn):
    """Fuse Conv2d() and BatchNorm2d() layers https://tehnokv.com/posts/fusing-batchnorm-and-conv/."""
    fusedconv = nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=True).requires_grad_(False).to(conv.weight.device)
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))
    b_conv = torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fusedconv

def _models_yolo_blocks_make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    (anchor_points, stride_tensor) = ([], [])
    assert feats is not None
    (dtype, device) = (feats[0].dtype, feats[0].device)
    for (i, stride) in enumerate(strides):
        (_, _, h, w) = feats[i].shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        (sy, sx) = torch.meshgrid(sy, sx, indexing='ij') if TORCH_1_10 else torch.meshgrid(sy, sx)
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return (torch.cat(anchor_points), torch.cat(stride_tensor))

def _models_yolo_blocks_dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    assert distance.shape[dim] == 4
    (lt, rb) = distance.split([2, 2], dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)

def _models_yolo_blocks_autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class _models_yolo_blocks_Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, _models_yolo_blocks_autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class _models_yolo_blocks_Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Concatenates a list of tensors along a specified dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass for the YOLOv8 mask Proto module."""
        return torch.cat(x, self.d)

class _models_yolo_blocks_DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        (b, _, a) = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)

class _models_yolo_blocks_Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = _models_yolo_blocks_Conv(c1, c_, k[0], 1)
        self.cv2 = _models_yolo_blocks_Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class _models_yolo_blocks_C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = _models_yolo_blocks_Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = _models_yolo_blocks_Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList((_models_yolo_blocks_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1]) for m in self.m))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend((m(y[-1]) for m in self.m))
        return self.cv2(torch.cat(y, 1))

class _models_yolo_blocks_SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2
        self.cv1 = _models_yolo_blocks_Conv(c1, c_, 1, 1)
        self.cv2 = _models_yolo_blocks_Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))

class _models_yolo_blocks_RepVGGDW(torch.nn.Module):

    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = _models_yolo_blocks_Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = _models_yolo_blocks_Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        conv = _models_yolo_blocks_fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = _models_yolo_blocks_fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)
        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias
        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])
        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b
        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)
        self.conv = conv
        del self.conv1

class _models_yolo_blocks_CIB(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Sequential(_models_yolo_blocks_Conv(c1, c1, 3, g=c1), _models_yolo_blocks_Conv(c1, 2 * c_, 1), _models_yolo_blocks_Conv(2 * c_, 2 * c_, 3, g=2 * c_) if not lk else _models_yolo_blocks_RepVGGDW(2 * c_), _models_yolo_blocks_Conv(2 * c_, c2, 1), _models_yolo_blocks_Conv(c2, c2, 3, g=c2))
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv1(x) if self.add else self.cv1(x)

class _models_yolo_blocks_C2fCIB(_models_yolo_blocks_C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList((_models_yolo_blocks_CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n)))

class _models_yolo_blocks_Attention(nn.Module):

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** (-0.5)
        nh_kd = nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = _models_yolo_blocks_Conv(dim, h, 1, act=False)
        self.proj = _models_yolo_blocks_Conv(dim, dim, 1, act=False)
        self.pe = _models_yolo_blocks_Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        (B, C, H, W) = x.shape
        N = H * W
        qkv = self.qkv(x)
        (q, k, v) = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split([self.key_dim, self.key_dim, self.head_dim], dim=2)
        attn = q.transpose(-2, -1) @ k * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x

class _models_yolo_blocks_PSA(nn.Module):

    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = _models_yolo_blocks_Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = _models_yolo_blocks_Conv(2 * self.c, c1, 1)
        self.attn = _models_yolo_blocks_Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(_models_yolo_blocks_Conv(self.c, self.c * 2, 1), _models_yolo_blocks_Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        (a, b) = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))

class _models_yolo_blocks_SCDown(nn.Module):

    def __init__(self, c1, c2, k, s):
        super().__init__()
        self.cv1 = _models_yolo_blocks_Conv(c1, c2, 1, 1)
        self.cv2 = _models_yolo_blocks_Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        return self.cv2(self.cv1(x))

class _models_yolo_blocks_Detect(nn.Module):
    """YOLOv8 Detect head for detection models."""
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        """Initializes the YOLOv8 detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        (c2, c3) = (max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100)))
        self.cv2 = nn.ModuleList((nn.Sequential(_models_yolo_blocks_Conv(x, c2, 3), _models_yolo_blocks_Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch))
        self.cv3 = nn.ModuleList((nn.Sequential(_models_yolo_blocks_Conv(x, c3, 3), _models_yolo_blocks_Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch))
        self.dfl = _models_yolo_blocks_DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def inference(self, x):
        shape = x[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            (self.anchors, self.strides) = (x.transpose(0, 1) for x in _models_yolo_blocks_make_anchors(x, self.stride, 0.5))
            self.shape = shape
        if self.export and self.format in ('saved_model', 'pb', 'tflite', 'edgetpu', 'tfjs'):
            box = x_cat[:, :self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4:]
        else:
            (box, cls) = x_cat.split((self.reg_max * 4, self.nc), 1)
        if self.export and self.format in ('tflite', 'edgetpu'):
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def forward_feat(self, x, cv2, cv3):
        y = []
        for i in range(self.nl):
            y.append(torch.cat((cv2[i](x[i]), cv3[i](x[i])), 1))
        return y

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        y = self.forward_feat(x, self.cv2, self.cv3)
        if self.training:
            return y
        return self.inference(y)

    def bias_init(self, imgsz=640):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self
        for (a, b, s) in zip(m.cv2, m.cv3, m.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:m.nc] = math.log(5 / m.nc / (imgsz / s) ** 2)

    def decode_bboxes(self, bboxes, anchors):
        """Decode bounding boxes."""
        if self.export:
            return _models_yolo_blocks_dist2bbox(bboxes, anchors, xywh=False, dim=1)
        return _models_yolo_blocks_dist2bbox(bboxes, anchors, xywh=True, dim=1)

class _models_yolo_blocks_v10Detect(_models_yolo_blocks_Detect):
    max_det = 300

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))
        self.cv3 = nn.ModuleList((nn.Sequential(nn.Sequential(_models_yolo_blocks_Conv(x, x, 3, g=x), _models_yolo_blocks_Conv(x, c3, 1)), nn.Sequential(_models_yolo_blocks_Conv(c3, c3, 3, g=c3), _models_yolo_blocks_Conv(c3, c3, 1)), nn.Conv2d(c3, self.nc, 1)) for (i, x) in enumerate(ch)))
        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        one2one = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        if not self.export:
            one2many = super().forward(x)
        if not self.training:
            one2one = self.inference(one2one)
            if not self.export:
                return {'one2many': one2many, 'one2one': one2one}
            else:
                assert self.max_det != -1
                (boxes, scores, labels) = _models_yolo_blocks_v10postprocess(one2one.permute(0, 2, 1), self.max_det, self.nc)
                return torch.cat([boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).to(boxes.dtype)], dim=-1)
        else:
            return {'one2many': one2many, 'one2one': one2one}

    def bias_init(self, imgsz=640):
        super().bias_init(imgsz=imgsz)
        'Initialize Detect() biases, WARNING: requires stride availability.'
        m = self
        for (a, b, s) in zip(m.one2one_cv2, m.one2one_cv3, m.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:m.nc] = math.log(5 / m.nc / (imgsz / s) ** 2)

class _models_yolo_blocks_v10Pose(_models_yolo_blocks_v10Detect):
    """YOLOv10 head with dual branches (one2many / one2one) and keypoint outputs."""

    def __init__(self, nc=80, kpt_shape=(17, 3), ch=()):
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList((nn.Sequential(_models_yolo_blocks_Conv(x, c4, 3), _models_yolo_blocks_Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch))
        self.one2one_cv4 = copy.deepcopy(self.cv4)

    def _forward_kpts(self, x, cv4, detach_inputs=False):
        """Run keypoint branch; return (B, nk, sum(H*W))."""
        bs = x[0].shape[0]
        feats = [xi.detach() for xi in x] if detach_inputs else x
        return torch.cat([cv4[i](feats[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)

    def kpts_decode(self, bs, kpts):
        """Decode keypoints (same as Pose)."""
        ndim = self.kpt_shape[1]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        y = kpts.clone()
        if ndim == 3:
            y[:, 2::3] = y[:, 2::3].sigmoid()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y

    def forward(self, x):
        bs = x[0].shape[0]
        kpt_many = self._forward_kpts(x, self.cv4)
        kpt_one = self._forward_kpts(x, self.one2one_cv4, detach_inputs=True)
        one2one = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        if not self.export:
            one2many = _models_yolo_blocks_Detect.forward(self, x)
        if self.training:
            return {'one2many': (one2many, kpt_many), 'one2one': (one2one, kpt_one)}
        one2one_inf = self.inference(one2one)
        pred_kpt_one = self.kpts_decode(bs, kpt_one)
        pred_kpt_many = self.kpts_decode(bs, kpt_many)
        if self.export:
            assert self.max_det != -1
            one2one_det = one2one_inf[0] if isinstance(one2one_inf, tuple) else one2one_inf
            one2one_out = torch.cat([one2one_det, pred_kpt_one], dim=1)
            (boxes, scores, labels, kpts) = _models_yolo_blocks_v10postprocess(one2one_out.permute(0, 2, 1), self.max_det, self.nc, nk=self.nk)
            return torch.cat([boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).to(boxes.dtype), kpts], dim=-1)
        return {'one2many': self._pack_pose_eval(one2many, kpt_many, pred_kpt_many), 'one2one': self._pack_pose_eval(one2one_inf, kpt_one, pred_kpt_one)}

    @staticmethod
    def _pack_pose_eval(det_out, kpt_raw, kpt_dec):
        """
        Align with v10Detect eval layout: (decoded, raw).
        decoded: (B, 4+nc+nk, A) — box + cls + keypoints after decode.
        raw: (det_feat_list, kpt_raw) — det (B,144,H,W)*3 + kpt (B,nk,A) before decode.
        """
        if isinstance(det_out, tuple):
            (det_dec, det_raw) = det_out
        else:
            (det_dec, det_raw) = (det_out, None)
        decoded = torch.cat([det_dec, kpt_dec], dim=1)
        return (decoded, (det_raw, kpt_raw))

def _models_yolo_blocks_v10postprocess(preds, max_det, nc=80, nk=0):
    """YOLOv10 end-to-end postprocess. Optional nk appends keypoint channels after class scores."""
    assert 4 + nc + nk == preds.shape[-1], f'expected {4 + nc + nk} channels, got {preds.shape[-1]}'
    if nk:
        (boxes, scores, kpts) = preds.split([4, nc, nk], dim=-1)
    else:
        (boxes, scores) = preds.split([4, nc], dim=-1)
        kpts = None
    max_scores = scores.amax(dim=-1)
    (max_scores, index) = torch.topk(max_scores, max_det, dim=-1)
    index = index.unsqueeze(-1)
    boxes = torch.gather(boxes, dim=1, index=index.repeat(1, 1, boxes.shape[-1]))
    scores = torch.gather(scores, dim=1, index=index.repeat(1, 1, scores.shape[-1]))
    if kpts is not None:
        kpts = torch.gather(kpts, dim=1, index=index.repeat(1, 1, nk))
    (scores, index) = torch.topk(scores.flatten(1), max_det, dim=-1)
    labels = index % nc
    index = index // nc
    boxes = boxes.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, boxes.shape[-1]))
    if kpts is not None:
        kpts = kpts.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, nk))
        return (boxes, scores, labels, kpts)
    return (boxes, scores, labels)
from types import SimpleNamespace
from typing import Optional
import torch
from torch import nn
from timm.layers import DropPath

def _models_attention__get_1d_sincos_pos_embed(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError(f'embed_dim must be even, got {embed_dim}')
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
    omega = 1.0 / 10000 ** (omega / (embed_dim / 2.0))
    out = torch.einsum('m,d->md', pos.reshape(-1), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

def _models_attention_build_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    (grid_y, grid_x) = torch.meshgrid(torch.arange(grid_h, dtype=torch.float32), torch.arange(grid_w, dtype=torch.float32), indexing='ij')
    emb_h = _models_attention__get_1d_sincos_pos_embed(embed_dim // 2, grid_y.reshape(-1))
    emb_w = _models_attention__get_1d_sincos_pos_embed(embed_dim // 2, grid_x.reshape(-1))
    return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0)

class _models_attention_Mlp(nn.Module):

    def __init__(self, in_features: int, hidden_features: Optional[int]=None, out_features: Optional[int]=None):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class _models_attention_Attention(nn.Module):

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (bsz, num_tokens, channels) = x.shape
        qkv = self.qkv(x).reshape(bsz, num_tokens, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        (q, k, v) = (qkv[0], qkv[1], qkv[2])
        attn = q @ k.transpose(-2, -1) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class _models_attention_Block(nn.Module):

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float=4.0, drop_path: float=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-06)
        self.attn = _models_attention_Attention(dim=dim, num_heads=num_heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-06)
        self.mlp = _models_attention_Mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
import math
import torch
from torch import nn
from torch.nn import functional as F

def _models_u2net_resize(x, size):
    return F.interpolate(x, size=(size, size) if isinstance(size, int) else size, mode='bilinear', align_corners=False)

class _models_u2net_ConvGN(nn.Sequential):

    def __init__(self, incoming, outgoing, dilation=1):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, padding=dilation, dilation=dilation, bias=False), nn.GroupNorm(math.gcd(8, outgoing), outgoing), nn.SiLU(inplace=False))

class _models_u2net_RSU(nn.Module):

    def __init__(self, incoming, mid, outgoing, depth=4, flat=False):
        super().__init__()
        self.flat = flat
        self.stem = _models_u2net_ConvGN(incoming, outgoing)
        count = 3 if flat else depth - 1
        self.encoder = nn.ModuleList((_models_u2net_ConvGN(outgoing if i == 0 else mid, mid, 2 ** i if flat else 1) for i in range(count)))
        self.bottom = _models_u2net_ConvGN(mid, mid, 8 if flat else 2)
        self.decoder = nn.ModuleList((_models_u2net_ConvGN(2 * mid, outgoing if i == 0 else mid, 2 ** i if flat else 1) for i in reversed(range(count))))

    def forward(self, x):
        stem = self.stem(x)
        (value, skips) = (stem, [])
        for (i, layer) in enumerate(self.encoder):
            if i and (not self.flat):
                value = F.max_pool2d(value, 2, 2, ceil_mode=True)
            value = layer(value)
            skips.append(value)
        value = self.bottom(value)
        for (layer, skip) in zip(self.decoder, reversed(skips)):
            value = layer(torch.cat((_models_u2net_resize(value, skip.shape[-2:]), skip), 1))
        return value + stem

class _models_u2net_SharedU2Decoder(nn.Module):
    """Nested RSU decoder over the SAME four ConvNeXt features used for UV."""

    def __init__(self, incoming=(68, 136, 272, 544), widths=(48, 96, 160, 224), mid=64, out_channels=3):
        super().__init__()
        self.deep = _models_u2net_RSU(incoming[3], mid, widths[3], flat=True)
        self.up = nn.ModuleList((_models_u2net_RSU(widths[s + 1] + incoming[s], mid, widths[s], depth=5 - s, flat=s == 2) for s in (2, 1, 0)))
        self.refine256 = _models_u2net_RSU(widths[0], 24, 32, depth=4)
        self.refine512 = _models_u2net_RSU(32, 16, 24, depth=4)
        self.head = nn.Conv2d(24, out_channels, 3, padding=1)

    def forward(self, features):
        value = self.deep(features[3])
        for (block, skip) in zip(self.up, reversed(features[:3])):
            value = block(torch.cat((_models_u2net_resize(value, skip.shape[-2:]), skip), 1))
        value = self.refine256(_models_u2net_resize(value, 256))
        value = self.refine512(_models_u2net_resize(value, 512))
        return self.head(value)
from typing import Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class _models_uv_LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for an NCHW tensor."""

    def __init__(self, channels: int, eps: float=1e-06) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class _models_uv_LightConvNeXtBlock(nn.Module):
    """A small depthwise ConvNeXt-style refinement block."""

    def __init__(self, channels: int, expansion: int=2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm = _models_uv_LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, hidden, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x

class _models_uv_UpFuseBlock(nn.Module):
    """U-Net upsample, concatenate a skip, project, and refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False), _models_uv_LayerNorm2d(out_channels), nn.GELU())
        self.refine = _models_uv_LightConvNeXtBlock(out_channels, expansion=2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.refine(self.project(torch.cat([x, skip], dim=1)))

class _models_uv_SpatialDecoderBlock(_models_attention_Block):
    """Global token block followed by a local residual on the image tokens.

    An optional prefix token participates in attention but is not convolved.
    """

    def __init__(self, dim: int, num_heads: int, grid_size: int, kernel_size: int, document_token: bool=True):
        super().__init__(dim, num_heads, mlp_ratio=4.0)
        self.grid_size = grid_size
        self.prefix_tokens = int(document_token)
        self.local_norm = nn.LayerNorm(dim, eps=1e-06)
        self.local_conv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.reset_local_branch()

    def reset_local_branch(self) -> None:
        nn.init.zeros_(self.local_conv.weight)
        nn.init.zeros_(self.local_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        if x.shape[1] != self.prefix_tokens + self.grid_size ** 2:
            raise ValueError('Spatial decoder token count does not match its image grid and prefix')
        image_tokens = x[:, self.prefix_tokens:, :]
        local = self.local_norm(image_tokens).transpose(1, 2).reshape(x.shape[0], x.shape[2], self.grid_size, self.grid_size)
        local = self.local_conv(local).flatten(2).transpose(1, 2)
        if self.prefix_tokens:
            return torch.cat([x[:, :self.prefix_tokens, :], image_tokens + local], dim=1)
        return image_tokens + local

class _models_uv_ConvNeXtV2TinyUNetDewarpModel(nn.Module):
    """Published ConvNeXtV2 -> U-Net -> spatial Transformer inverse-UV model.

    Layer counts, channel widths and document-token policy come from config.json.
    """

    def __init__(self, input_size: int=512, uv_size: int=128, backbone_name: str='convnextv2_tiny', unet_channels: Sequence[int]=(96, 192, 384, 384), encoder_token_dim: int=768, decoder_embed_dim: int=512, decoder_depth: int=4, decoder_num_heads: int=16, patch_size: int=16, normalize_input: bool=True, backbone_depths: Optional[Sequence[int]]=None, backbone_dims: Optional[Sequence[int]]=None, decoder_local_kernel: int=0, decoder_document_token: bool=True) -> None:
        super().__init__()
        if input_size % 32 != 0:
            raise ValueError(f'input_size must be divisible by 32, got {input_size}')
        if input_size % patch_size != 0 or patch_size % 4 != 0:
            raise ValueError(f'patch_size must divide input_size and be divisible by 4, got input_size={input_size} patch_size={patch_size}')
        if len(unet_channels) != 4:
            raise ValueError(f'expected four U-Net channel values, got {tuple(unet_channels)}')
        if not isinstance(decoder_local_kernel, int) or decoder_local_kernel < 0 or (decoder_local_kernel and decoder_local_kernel % 2 == 0):
            raise ValueError('decoder_local_kernel must be zero or a positive odd integer')
        self.input_size = input_size
        self.uv_size = uv_size
        self.backbone_name = backbone_name
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = patch_size * patch_size * 2
        self.decoder_depth = decoder_depth
        self.decoder_local_kernel = decoder_local_kernel
        self.decoder_document_token = decoder_document_token
        self.normalize_input = normalize_input
        backbone_kwargs = {}
        for (name, values) in (('depths', backbone_depths), ('dims', backbone_dims)):
            if values is not None:
                if len(values) != 4 or any((int(v) != v or v <= 0 for v in values)):
                    raise ValueError(f'backbone {name} must contain four positive integers')
                backbone_kwargs[name] = tuple((int(v) for v in values))
        self.backbone = timm.create_model(backbone_name, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3), **backbone_kwargs)
        backbone_channels = tuple(self.backbone.feature_info.channels())
        backbone_strides = tuple(self.backbone.feature_info.reduction())
        if backbone_strides != (4, 8, 16, 32):
            raise RuntimeError(f'expected ConvNeXt pyramid strides (4, 8, 16, 32), got {backbone_strides}')
        (c1, c2, c3, c4) = (int(x) for x in unet_channels)
        (b1, b2, b3, b4) = backbone_channels
        self.deep_project = nn.Sequential(nn.Conv2d(b4, c4, 1, bias=False), _models_uv_LayerNorm2d(c4), nn.GELU(), _models_uv_LightConvNeXtBlock(c4, expansion=2))
        self.up3 = _models_uv_UpFuseBlock(c4, b3, c3)
        self.up2 = _models_uv_UpFuseBlock(c3, b2, c2)
        self.up1 = _models_uv_UpFuseBlock(c2, b1, c1)
        token_stride = patch_size // 4
        self.unet_to_tokens = nn.Conv2d(c1, encoder_token_dim, kernel_size=token_stride, stride=token_stride)
        self.decoder_embed = nn.Linear(encoder_token_dim, decoder_embed_dim)
        decoder_image_pos = _models_attention_build_2d_sincos_pos_embed(decoder_embed_dim, self.grid_size, self.grid_size)
        self.decoder_pos_embed = nn.Parameter(torch.cat([torch.zeros(1, 1, decoder_embed_dim), decoder_image_pos], dim=1) if decoder_document_token else decoder_image_pos, requires_grad=False)
        self.decoder_blocks = nn.ModuleList([_models_uv_SpatialDecoderBlock(decoder_embed_dim, decoder_num_heads, self.grid_size, decoder_local_kernel, decoder_document_token) if decoder_local_kernel else _models_attention_Block(decoder_embed_dim, decoder_num_heads, mlp_ratio=4.0) for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-06)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim)
        (identity_y, identity_x) = torch.meshgrid(torch.arange(uv_size, dtype=torch.float32), torch.arange(uv_size, dtype=torch.float32), indexing='ij')
        self.register_buffer('identity_pix_128', torch.stack([identity_x, identity_y], dim=-1).unsqueeze(0), persistent=False)
        self.register_buffer('input_mean', torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('input_std', torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self._init_new_layers()
        for block in self.decoder_blocks:
            if isinstance(block, _models_uv_SpatialDecoderBlock):
                block.reset_local_branch()

    def _init_new_layers(self) -> None:
        modules = [self.deep_project, self.up3, self.up2, self.up1, self.unet_to_tokens, self.decoder_embed, self.decoder_blocks, self.decoder_norm, self.decoder_pred]
        for root in modules:
            for module in root.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor | list[torch.Tensor]]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f'expected input [B,3,H,W], got {tuple(x.shape)}')
        if x.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f'expected input size {(self.input_size, self.input_size)}, got {tuple(x.shape[-2:])}')
        backbone_input = x
        if self.normalize_input:
            backbone_input = (x - self.input_mean.to(x.dtype)) / self.input_std.to(x.dtype)
        features = self.backbone(backbone_input)
        unet = self.deep_project(features[3])
        unet = self.up3(unet, features[2])
        unet = self.up2(unet, features[1])
        unet = self.up1(unet, features[0])
        token_map = self.unet_to_tokens(unet)
        if token_map.shape[-2:] != (self.grid_size, self.grid_size):
            raise RuntimeError(f'token grid mismatch: expected {(self.grid_size, self.grid_size)}, got {tuple(token_map.shape[-2:])}')
        tokens = token_map.flatten(2).permute(0, 2, 1).contiguous()
        encoder_tokens = torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1) if self.decoder_document_token else tokens
        decoder_tokens = self.decoder_embed(encoder_tokens)
        decoded = decoder_tokens + self.decoder_pos_embed.to(device=x.device, dtype=decoder_tokens.dtype)
        for block in self.decoder_blocks:
            decoded = block(decoded)
        decoded = self.decoder_norm(decoded)
        patches = self.decoder_pred(decoded)
        if self.decoder_document_token:
            patches = patches[:, 1:, :]
        patches = patches.reshape(x.shape[0], self.grid_size, self.grid_size, self.patch_size, self.patch_size, 2)
        pred_flow_512 = torch.einsum('nhwpqc->nchpwq', patches).reshape(x.shape[0], 2, self.input_size, self.input_size)
        delta_pix_128 = F.interpolate(pred_flow_512, size=(self.uv_size, self.uv_size), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).contiguous()
        delta_pix_128 = (delta_pix_128 * (float(self.uv_size) / float(self.input_size))).float()
        identity_pix_128 = self.identity_pix_128.to(device=x.device, dtype=torch.float32)
        grid_pix_128 = identity_pix_128 + delta_pix_128
        grid_small = (grid_pix_128 + 0.5) * (2.0 / float(self.uv_size)) - 1.0
        identity_uv = identity_pix_128 / float(max(self.uv_size - 1, 1))
        delta_uv_dense = delta_pix_128 / float(max(self.uv_size - 1, 1))
        uv_dense = identity_uv + delta_uv_dense
        return {'grid_small': grid_small, 'grid_pix_128': grid_pix_128, 'identity_pix_128': identity_pix_128, 'delta_pix_128': delta_pix_128, 'uv_dense': uv_dense, 'delta_uv_dense': delta_uv_dense, 'pred_flow_512': pred_flow_512, 'features': features, 'unet_feature': unet, 'tokens': tokens, 'encoder_tokens': encoder_tokens, 'decoder_tokens': decoder_tokens}
import torch
from torch import nn

class _models_stage1_Stage1(nn.Module):

    def __init__(self, uv_config, config):
        super().__init__()
        self.uv_config = dict(uv_config)
        self.config = dict(config)
        self.geometry = _models_uv_ConvNeXtV2TinyUNetDewarpModel(**uv_config)
        common = dict(incoming=uv_config['backbone_dims'], widths=config['shared_widths'], mid=config['shared_mid'])
        self.shadow_decoder = _models_u2net_SharedU2Decoder(out_channels=3, **common)
        self.seg_decoder = _models_u2net_SharedU2Decoder(out_channels=1, **common)
        self.num_classes = 7
        self.cls_head = nn.Sequential(nn.LayerNorm(uv_config['backbone_dims'][-1]), nn.Linear(uv_config['backbone_dims'][-1], 256), nn.GELU(), nn.Linear(256, 7))

    def forward(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            geo = self.geometry(rgb.float())
        shadow = self.shadow_decoder(geo['features']).sigmoid().float()
        logits = self.seg_decoder(geo['features']).float()
        pooled = geo['features'][-1].mean(dim=(-2, -1))
        cls_logits = self.cls_head(pooled).float()
        return dict(uv=geo['grid_small'], delta_pix=geo['delta_pix_128'], shadow=shadow, seg_logits=logits, finger=logits.sigmoid(), cls_logits=cls_logits, cls_scores=cls_logits.softmax(-1))
import ast
import math
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from torch import nn

def _models_crop_nms(boxes, scores, iou_threshold):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        b = boxes[order[1:]]
        x1 = torch.maximum(boxes[i, 0], b[:, 0])
        y1 = torch.maximum(boxes[i, 1], b[:, 1])
        x2 = torch.minimum(boxes[i, 2], b[:, 2])
        y2 = torch.minimum(boxes[i, 3], b[:, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]).clamp(min=0) * (boxes[i, 3] - boxes[i, 1]).clamp(min=0)
        area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
        iou = inter / (area_i + area - inter).clamp(min=torch.finfo(boxes.dtype).eps)
        order = order[1:][iou <= iou_threshold]
    return torch.stack(keep) if keep else order.new_empty((0,), dtype=torch.long)

class _models_crop_InferencePose(_models_yolo_blocks_v10Pose):
    """One-to-one detection and keypoint inference."""

    def __init__(self, nc=1, kpt_shape=(4, 3), ch=()):
        super().__init__(nc, kpt_shape, ch)
        del self.cv2, self.cv3, self.cv4

    def forward(self, x):
        if self.training or self.export:
            raise RuntimeError('This head supports inference only')
        bs = x[0].shape[0]
        kpt = self._forward_kpts(x, self.one2one_cv4, detach_inputs=True)
        detection = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        decoded = self.inference(detection)
        return {'one2one': self._pack_pose_eval(decoded, kpt, self.kpts_decode(bs, kpt))}

class _models_crop_CropModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config['graph']
        (depth, width, max_channels) = d['scales'][d['scale']]
        allowed = {name: _crop_block_lookup(name) for name in ('Conv', 'C2f', 'SCDown', 'C2fCIB', 'SPPF', 'PSA', 'Concat', 'v10Pose')}
        allowed['nn.Upsample'] = nn.Upsample
        if config.get('inference_head') == 'one2one_only':
            allowed['v10Pose'] = _models_crop_InferencePose
        channels = [3]
        layers = []
        for (i, (source, repeat, name, raw_args)) in enumerate(d['backbone'] + d['head']):
            if name not in allowed:
                raise ValueError(f'Unsupported crop graph block: {name}')
            cls = allowed[name]
            args = []
            for arg in raw_args:
                if isinstance(arg, str):
                    if arg in ('nc', 'kpt_shape'):
                        arg = d[arg]
                    else:
                        try:
                            arg = ast.literal_eval(arg)
                        except (ValueError, SyntaxError):
                            pass
                args.append(arg)
            repeats = max(round(repeat * depth), 1) if repeat > 1 else repeat
            if name in ('Conv', 'C2f', 'SCDown', 'C2fCIB', 'SPPF', 'PSA'):
                c2 = math.ceil(min(args[0], max_channels) * width / 8) * 8
                args = [channels[source], c2, *args[1:]]
                if name in ('C2f', 'C2fCIB'):
                    args.insert(2, repeats)
                    repeats = 1
            elif name == 'Concat':
                c2 = sum((channels[j] for j in source))
            elif name == 'v10Pose':
                args.append([channels[j] for j in source])
            else:
                c2 = channels[source]
            layer = nn.Sequential(*(cls(*args) for _ in range(repeats))) if repeats > 1 else cls(*args)
            (layer.i, layer.f) = (i, source)
            layers.append(layer)
            if i == 0:
                channels = []
            channels.append(c2)
        self.model = nn.Sequential(*layers)
        head = self.model[-1]
        head.stride = torch.tensor(config['strides'], dtype=torch.float32)
        head.inplace = True
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = config['batch_norm_eps']
            if isinstance(module, (nn.SiLU, nn.ReLU, nn.ReLU6, nn.Hardswish, nn.LeakyReLU)):
                module.inplace = True
        self.eval()
        if config.get('fused'):
            self.fuse()

    def fuse(self):
        for module in self.model.modules():
            if isinstance(module, _models_yolo_blocks_Conv) and hasattr(module, 'bn'):
                module.conv = _models_yolo_blocks_fuse_conv_and_bn(module.conv, module.bn)
                delattr(module, 'bn')
                module.forward = module.forward_fuse
            if isinstance(module, _models_yolo_blocks_RepVGGDW):
                module.fuse()
                module.forward = module.forward_fuse
        return self

    def _apply(self, fn):
        super()._apply(fn)
        head = self.model[-1]
        head.stride = fn(head.stride)
        head.anchors = fn(head.anchors)
        head.strides = fn(head.strides)
        return self

    def forward(self, x):
        saved = []
        for layer in self.model:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x)
        return x['one2one'][0]

    @torch.inference_mode()
    def predict(self, source, imgsz=960, rect=True, conf=0.25, iou=0.7, max_det=300, device='cpu', verbose=False):
        (h, w) = source.shape[:2]
        gain = min(imgsz / h, imgsz / w)
        (nw, nh) = (round(w * gain), round(h * gain))
        (dw, dh) = ((imgsz - nw) % 32 / 2, (imgsz - nh) % 32 / 2)
        resized = cv2.resize(source, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else source
        (top, bottom) = (round(dh - 0.1), round(dh + 0.1))
        (left, right) = (round(dw - 0.1), round(dw + 0.1))
        image = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = torch.from_numpy(np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)))[None]
        x = x.to(next(self.parameters()).device).float() / 255
        pred = self(x).transpose(-1, -2)
        (boxes, scores, labels, kpts) = _models_yolo_blocks_v10postprocess(pred, max_det, 1, nk=12)
        (boxes, scores, kpts) = (boxes[0], scores[0], kpts[0])
        half = boxes[:, 2:] / 2
        boxes = torch.cat((boxes[:, :2] - half, boxes[:, :2] + half), -1)
        valid = scores > conf
        (boxes, scores, kpts) = (boxes[valid], scores[valid], kpts[valid])
        keep = _models_crop_nms(boxes, scores, iou)[:max_det]
        (scores, kpts) = (scores[keep], kpts[keep].reshape(-1, 4, 3))
        (ih, iw) = image.shape[:2]
        gain = min(ih / h, iw / w)
        (pad_x, pad_y) = ((iw - w * gain) / 2, (ih - h * gain) / 2)
        kpts[..., 0] = (kpts[..., 0] - pad_x) / gain
        kpts[..., 1] = (kpts[..., 1] - pad_y) / gain
        kpts[..., 2] = 1
        result = SimpleNamespace(boxes=_models_crop_Boxes(scores), keypoints=SimpleNamespace(data=kpts))
        return [result]

class _models_crop_Boxes:

    def __init__(self, scores):
        self.conf = scores

    def __len__(self):
        return len(self.conf)
import hashlib
import json
from pathlib import Path
from safetensors.torch import load_file

def _weights_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _weights_read_config(path):
    path = Path(path).expanduser().absolute()
    cfg = json.loads(path.read_text())
    if cfg.get('schema') != 3 or cfg.get('weight_format') != 'safetensors':
        raise ValueError('Expected CZUR Doc Safetensors configuration schema 3')
    root = path.parent.resolve()
    for entry in cfg['weights'].values():
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.safetensors':
            raise ValueError('Weight must be a Safetensors file inside the model directory')
        weight = root / relative
        if _weights_sha256(weight) != entry['sha256']:
            raise ValueError(f'Weight fingerprint changed: {weight.name}')
        entry['path'] = str(weight)
    return cfg

def _weights_load_component(config, name, device='cpu'):
    if name == 'stage1':
        cfg = config['models'][name]
        model = _models_stage1_Stage1(cfg['uv_config'], cfg['model_config'])
    elif True:
        if name == 'crop':
            model = _models_crop_CropModel(config['models'][name])
        else:
            raise ValueError(f'Unknown model component: {name}')
    model.load_state_dict(load_file(config['weights'][name]['path'], device='cpu'), strict=True)
    model.eval().requires_grad_(False)
    if name == 'crop' and config['models'][name].get('fuse_for_inference', True):
        model.fuse()
    return model.to(device)
from pathlib import Path
import threading
import cv2
import numpy as np
from PIL import Image, ImageOps

class CzurDocTextImageUnwarping:

    def __init__(self, *, model_dir=None, device='cuda', threads=4, **kwargs):
        import torch
        from huggingface_hub import snapshot_download
        if threads < 1:
            raise ValueError('threads must be positive')
        if model_dir is None:
            model_dir = snapshot_download('CZUR-Research/czur_doc_small', allow_patterns=['config.json', 'weights/*.safetensors', 'LICENSE', 'LICENSES/*'])
        self.config = _weights_read_config(Path(model_dir) / 'config.json')
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self.detector = _weights_load_component(self.config, 'crop', self.device)
        self.stage1 = _weights_load_component(self.config, 'stage1', self.device)

    def predict(self, input, **kwargs):
        import torch
        if isinstance(input, (str, Path)):
            with Image.open(input) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
        else:
            rgb = np.asarray(input)
            if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8:
                raise ValueError('input must be a path or uint8 HWC RGB/RGBA image')
            rgb = rgb[:, :, :3]
        source = rgb[:, :, ::-1].copy()
        with self._lock, torch.inference_mode():
            crop = source
            matrix = np.eye(3)
            found = _detection_detect_quad(self.detector, source, self.device)
            if found is not None and found[0] is not None:
                quad = _crop_geometry_order_quad(found[1])
                (w, h) = _crop_geometry_crop_size(quad, upscale=False)
                target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
                (matrix, _) = cv2.findHomography(quad, target, 0)
                if matrix is None:
                    raise ValueError('Cannot solve crop homography')
                crop = _crop_geometry_perspective_sample(source, matrix, (w, h))
            small = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(small[:, :, ::-1].copy()).permute(2, 0, 1)[None]
            pred = self.stage1(tensor.to(self.device).float() / 255)
            uv = pred['uv'][0].float().cpu().numpy()
            shadow = pred['shadow'][0].float().permute(1, 2, 0).cpu().numpy()
            finger = pred['finger'][0, 0].float().cpu().numpy()
            if not all((np.isfinite(a).all() for a in (uv, shadow, finger))):
                raise ValueError('Nonfinite Stage1 prediction')
            stages = _geometry_rectify_heads(rgb.astype(np.float32) / 255, uv, shadow, finger, crop.shape[:2], crop.shape[:2], np.linalg.inv(matrix), blur=self.config.get('blur_uv', True), dewarp=True, fill='white')
            image = np.rint(np.clip(stages['filled'], 0, 1) * 255).astype(np.uint8)
        return [{'img': image, 'input_path': str(input) if isinstance(input, (str, Path)) else None}]

    def close(self):
        with self._lock:
            self.detector = None
            self.stage1 = None

def _crop_block_lookup(name):
    return {'Conv': _models_yolo_blocks_Conv, 'C2f': _models_yolo_blocks_C2f, 'SCDown': _models_yolo_blocks_SCDown, 'C2fCIB': _models_yolo_blocks_C2fCIB, 'SPPF': _models_yolo_blocks_SPPF, 'PSA': _models_yolo_blocks_PSA, 'Concat': _models_yolo_blocks_Concat, 'v10Pose': _models_yolo_blocks_v10Pose}[name]
