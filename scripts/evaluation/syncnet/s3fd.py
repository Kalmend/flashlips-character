"""
S3FD face detector (Zhang et al., ICCV 2017) as used by joonson/syncnet_python's
run_pipeline.py to find the face track that SyncNet scores: the network, prior boxes,
decoding and non-maximum suppression of its detectors/s3fd package, with the same
pre-processing and thresholds. MIT licence: see LICENSE here.
"""

from itertools import product
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Per-channel means subtracted from the input, in BGR order (detectors/s3fd/__init__.py)
_IMG_MEAN_BGR = np.array([104.0, 117.0, 123.0], dtype=np.float32)[:, None, None]


def nms_numpy(dets: np.ndarray, thresh: float) -> np.ndarray:
    """Greedy NMS on (N, 5) [x1, y1, x2, y2, score] boxes; indices kept, best first."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return np.array(keep).astype(np.intp)


def _decode(loc: torch.Tensor, priors: torch.Tensor, variances: Tuple[float, float]) -> torch.Tensor:
    boxes = torch.cat((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * torch.exp(loc[:, 2:] * variances[1])), 1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def _nms_torch(boxes: torch.Tensor, scores: torch.Tensor, overlap: float, top_k: int):
    keep = scores.new(scores.size(0)).zero_().long()
    if boxes.numel() == 0:
        return keep, 0
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = torch.mul(x2 - x1, y2 - y1)
    _, idx = scores.sort(0)
    idx = idx[-top_k:]
    count = 0
    while idx.numel() > 0:
        i = idx[-1]
        keep[count] = i
        count += 1
        if idx.size(0) == 1:
            break
        idx = idx[:-1]
        xx1 = torch.clamp(torch.index_select(x1, 0, idx), min=x1[i])
        yy1 = torch.clamp(torch.index_select(y1, 0, idx), min=y1[i])
        xx2 = torch.clamp(torch.index_select(x2, 0, idx), max=x2[i])
        yy2 = torch.clamp(torch.index_select(y2, 0, idx), max=y2[i])
        inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
        union = (torch.index_select(area, 0, idx) - inter) + area[i]
        idx = idx[(inter / union).le(overlap)]
    return keep, count


class _Detect:
    """Box decoding and per-class NMS of the S3FD head."""

    def __init__(self, num_classes=2, top_k=750, nms_thresh=0.3, conf_thresh=0.05,
                 variance=(0.1, 0.2), nms_top_k=5000):
        self.num_classes = num_classes
        self.top_k = top_k
        self.nms_thresh = nms_thresh
        self.conf_thresh = conf_thresh
        self.variance = variance
        self.nms_top_k = nms_top_k

    def __call__(self, loc_data, conf_data, prior_data) -> torch.Tensor:
        num = loc_data.size(0)
        num_priors = prior_data.size(0)
        conf_preds = conf_data.view(num, num_priors, self.num_classes).transpose(2, 1)
        batch_priors = prior_data.view(-1, num_priors, 4).expand(num, num_priors, 4).contiguous().view(-1, 4)
        decoded_boxes = _decode(loc_data.view(-1, 4), batch_priors, self.variance).view(num, num_priors, 4)
        output = torch.zeros(num, self.num_classes, self.top_k, 5)
        for i in range(num):
            boxes = decoded_boxes[i].clone()
            conf_scores = conf_preds[i].clone()
            for cl in range(1, self.num_classes):
                c_mask = conf_scores[cl].gt(self.conf_thresh)
                scores = conf_scores[cl][c_mask]
                l_mask = c_mask.unsqueeze(1).expand_as(boxes)
                boxes_ = boxes[l_mask].view(-1, 4)
                ids, count = _nms_torch(boxes_, scores, self.nms_thresh, self.nms_top_k)
                count = min(count, self.top_k)
                output[i, cl, :count] = torch.cat(
                    (scores[ids[:count]].unsqueeze(1), boxes_[ids[:count]]), 1)
        return output


def _prior_boxes(input_size: Tuple[int, int], feature_maps: List[Tuple[int, int]]) -> torch.Tensor:
    imh, imw = input_size
    min_sizes = [16, 32, 64, 128, 256, 512]
    steps = [4, 8, 16, 32, 64, 128]
    mean = []
    for k, (feath, featw) in enumerate(feature_maps):
        for i, j in product(range(feath), range(featw)):
            f_kw = imw / steps[k]
            f_kh = imh / steps[k]
            mean += [(j + 0.5) / f_kw, (i + 0.5) / f_kh, min_sizes[k] / imw, min_sizes[k] / imh]
    return torch.FloatTensor(mean).view(-1, 4)


class _L2Norm(nn.Module):
    def __init__(self, n_channels: int, scale: float):
        super().__init__()
        self.eps = 1e-10
        self.weight = nn.Parameter(torch.full((n_channels,), float(scale)))

    def forward(self, x):
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt() + self.eps
        return self.weight.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand_as(x) * torch.div(x, norm)


class S3FDNet(nn.Module):
    """The S3FD network of syncnet_python's detectors/s3fd/nets.py (same parameter names)."""

    def __init__(self):
        super().__init__()
        self.vgg = nn.ModuleList([
            nn.Conv2d(3, 64, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2, ceil_mode=True),
            nn.Conv2d(256, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(512, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(512, 1024, 3, 1, padding=6, dilation=6), nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, 1, 1), nn.ReLU(inplace=True),
        ])
        self.L2Norm3_3 = _L2Norm(256, 10)
        self.L2Norm4_3 = _L2Norm(512, 8)
        self.L2Norm5_3 = _L2Norm(512, 5)
        self.extras = nn.ModuleList([
            nn.Conv2d(1024, 256, 1, 1),
            nn.Conv2d(256, 512, 3, 2, padding=1),
            nn.Conv2d(512, 128, 1, 1),
            nn.Conv2d(128, 256, 3, 2, padding=1),
        ])
        self.loc = nn.ModuleList([
            nn.Conv2d(256, 4, 3, 1, padding=1),
            nn.Conv2d(512, 4, 3, 1, padding=1),
            nn.Conv2d(512, 4, 3, 1, padding=1),
            nn.Conv2d(1024, 4, 3, 1, padding=1),
            nn.Conv2d(512, 4, 3, 1, padding=1),
            nn.Conv2d(256, 4, 3, 1, padding=1),
        ])
        self.conf = nn.ModuleList([
            nn.Conv2d(256, 4, 3, 1, padding=1),
            nn.Conv2d(512, 2, 3, 1, padding=1),
            nn.Conv2d(512, 2, 3, 1, padding=1),
            nn.Conv2d(1024, 2, 3, 1, padding=1),
            nn.Conv2d(512, 2, 3, 1, padding=1),
            nn.Conv2d(256, 2, 3, 1, padding=1),
        ])
        self.softmax = nn.Softmax(dim=-1)
        self.detect = _Detect()
        self._priors: Dict[Tuple[int, ...], torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = tuple(x.size()[2:])
        sources, loc, conf = [], [], []
        for k in range(16):
            x = self.vgg[k](x)
        sources.append(self.L2Norm3_3(x))
        for k in range(16, 23):
            x = self.vgg[k](x)
        sources.append(self.L2Norm4_3(x))
        for k in range(23, 30):
            x = self.vgg[k](x)
        sources.append(self.L2Norm5_3(x))
        for k in range(30, len(self.vgg)):
            x = self.vgg[k](x)
        sources.append(x)
        for k, v in enumerate(self.extras):
            x = F.relu(v(x), inplace=True)
            if k % 2 == 1:
                sources.append(x)

        # Max-out background label on the first head (S3FD §3.3)
        loc_x = self.loc[0](sources[0])
        conf_x = self.conf[0](sources[0])
        max_conf, _ = torch.max(conf_x[:, 0:3, :, :], dim=1, keepdim=True)
        conf_x = torch.cat((max_conf, conf_x[:, 3:, :, :]), dim=1)
        loc.append(loc_x.permute(0, 2, 3, 1).contiguous())
        conf.append(conf_x.permute(0, 2, 3, 1).contiguous())
        for i in range(1, len(sources)):
            conf.append(self.conf[i](sources[i]).permute(0, 2, 3, 1).contiguous())
            loc.append(self.loc[i](sources[i]).permute(0, 2, 3, 1).contiguous())

        feature_maps = [(o.size(1), o.size(2)) for o in loc]
        key = size + tuple(d for fm in feature_maps for d in fm)
        if key not in self._priors:
            self._priors[key] = _prior_boxes(size, feature_maps)
        loc = torch.cat([o.view(o.size(0), -1) for o in loc], 1)
        conf = torch.cat([o.view(o.size(0), -1) for o in conf], 1)
        return self.detect(
            loc.view(loc.size(0), -1, 4),
            self.softmax(conf.view(conf.size(0), -1, 2)),
            self._priors[key].to(loc.device),
        )


class S3FD:
    """Face boxes of one RGB image, as syncnet_python's S3FD.detect_faces returns them."""

    def __init__(self, weights_path, device: torch.device):
        self.device = device
        self.net = S3FDNet().to(device)
        self.net.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def detect_faces(self, image_rgb: np.ndarray, conf_th: float, scale: float, nms_iou: float) -> np.ndarray:
        """(N, 5) boxes [x1, y1, x2, y2, score] in the pixels of *image_rgb* (H, W, 3) uint8."""
        h, w = image_rgb.shape[:2]
        scaled = cv2.resize(image_rgb, dsize=(0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        # RGB → BGR, subtract the BGR means, back to RGB (the reference's channel shuffle)
        x = np.transpose(scaled, (2, 0, 1))[[2, 1, 0]].astype(np.float32)
        x -= _IMG_MEAN_BGR
        x = x[[2, 1, 0]]
        detections = self.net(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(self.device))

        bboxes = np.empty(shape=(0, 5))
        box_scale = torch.Tensor([w, h, w, h])
        for i in range(detections.size(1)):
            j = 0
            while detections[0, i, j, 0] > conf_th:
                score = detections[0, i, j, 0]
                pt = (detections[0, i, j, 1:] * box_scale).cpu().numpy()
                bboxes = np.vstack((bboxes, (pt[0], pt[1], pt[2], pt[3], float(score))))
                j += 1
        if len(bboxes) == 0:
            return bboxes
        return bboxes[nms_numpy(bboxes, nms_iou)]
