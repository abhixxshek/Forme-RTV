"""Reuse launches for the two fixed-shape convolutional feature extractors."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import torch


class Replay:
    """Single-stream inference only. Consumers finish before the next call."""

    def __init__(self, forward):
        self.forward = forward
        self.graph = None
        self.disabled = False
        self.signature = None

    def __call__(self, data):
        if self.disabled or not data.is_cuda or torch.is_grad_enabled():
            return self.forward(data)

        signature = (data.shape, data.dtype, data.device, data.stride())
        if signature != self.signature:
            # The DensePose feature pyramid changes size on camera rotation.
            self.signature = signature
            self.graph = None
            self.output = None
            self.buffer = torch.empty_like(data)
            self.stream = torch.cuda.Stream(device=data.device)
            self.warmup = 3

        self.buffer.copy_(data)
        if self.warmup:
            self.warmup -= 1
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = self.forward(self.buffer)
            current.wait_stream(self.stream)
            return result

        if self.graph is None:
            try:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.output = self.forward(self.buffer)
            except RuntimeError:
                logging.exception("CUDA capture unavailable, continuing with eager inference")
                self.disabled = True
                self.graph = None
                return self.forward(data)
        self.graph.replay()
        return self.output


@torch.inference_mode()
def accelerate_densepose(model):
    from detectron2.layers import batched_nms
    from detectron2.structures import Boxes, Instances
    from VITON.pyramid import unpack
    from VITON.trt_engine import load

    backbone = model.backbone.forward
    rpn = model.proposal_generator
    roi = model.roi_heads
    # The common single-person head runs on fixed buffers. This avoids
    # allocator-dependent convolution choices and repeated kernel launches.
    head = roi.densepose_head
    regular = head.forward
    single = Replay(regular)
    example = torch.zeros(1, 256, 28, 28, device="cuda")
    for _ in range(4):
        single(example)

    def chart_features(data):
        if data.shape == example.shape and data.is_contiguous() and data.dtype == example.dtype:
            return single(data)
        return regular(data)

    head.forward = chart_features
    predictor = roi.densepose_predictor
    predict = predictor.forward
    predict_single = Replay(predict)
    features_sample = torch.zeros(1, 512, 28, 28, device="cuda")
    for _ in range(4):
        predict_single(features_sample)

    def chart_output(data):
        if data.shape == features_sample.shape and data.is_contiguous() and data.dtype == features_sample.dtype:
            return predict_single(data)
        return predict(data)

    predictor.forward = chart_output
    shape = engine = anchors = None

    def pyramid_and_proposals(data):
        nonlocal shape, engine, anchors
        h, w = data.shape[-2:]
        if shape != (h, w):
            shape = (h, w)
            anchors = None
            engine = None
            mode = os.getenv("RTV_FPN_TRT", "0")
            if mode != "0":
                prefix = "fpn32" if mode == "32" else "fpn"
                engine = load(f"{prefix}_{h}x{w}")
            print("DensePose FPN", shape, "TensorRT" if engine else "PyTorch", flush=True)
        features = unpack(engine(data), h, w) if engine else backbone(data)
        levels = [features[k] for k in rpn.in_features]
        scores, deltas = rpn.rpn_head(levels)
        scores = [s.permute(0, 2, 3, 1).flatten(1) for s in scores]
        deltas = [d.reshape(1, -1, 4, *d.shape[-2:]).permute(0, 3, 4, 1, 2).flatten(1, 3)
                  for d in deltas]
        if anchors is None:
            anchors = rpn.anchor_generator(levels)
        # Preserve Detectron's per-level top-k and ordering. Only the selected
        # anchors need decoding. Everything up to clipping is shape-static.
        candidates = []
        for i, (score, delta, anchor) in enumerate(zip(scores, deltas, anchors)):
            k = min(score.shape[1], rpn.pre_nms_topk[False])
            values, indices = score[0].topk(k)
            boxes = rpn.box2box_transform.apply_deltas(
                delta[0].index_select(0, indices), anchor.tensor.index_select(0, indices))
            candidates.append((boxes, values, torch.full_like(indices, i)))
        if roi.use_decoder:
            # The decoder only depends on FPN features. Schedule it before
            # variable-size NMS and ROI pooling, in the same CUDA graph.
            features["rtv_decoded"] = roi.decoder([features[k] for k in roi.in_features])
        return features, tuple(torch.cat(parts) for parts in zip(*candidates))

    replay = Replay(pyramid_and_proposals)

    def extract(data):
        features, candidates = replay(data)
        # Copy the mapping so the graph retains its outputs after pop().
        return dict(features, proposals=candidates)

    def proposals(images, features, gt_instances=None):
        boxes, scores, levels = features.pop("proposals")
        height, width = images.image_sizes[0]
        valid = torch.isfinite(boxes).all(1) & torch.isfinite(scores)
        boxes[:, ::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        valid &= Boxes(boxes).nonempty(threshold=rpn.min_box_size)
        indices = valid.nonzero().flatten()
        boxes, scores, levels = (x.index_select(0, indices) for x in (boxes, scores, levels))
        keep = batched_nms(boxes, scores, levels, rpn.nms_thresh)[:rpn.post_nms_topk[False]]
        result = Instances((height, width))
        result.proposal_boxes = Boxes(boxes.index_select(0, keep))
        result.objectness_logits = scores.index_select(0, keep)
        return [result], {}

    model.backbone.forward = extract
    rpn.forward = proposals
    return replay


class JointParents:
    """ROMP indexes GPU joints by a slice, but Python lists by scalar."""
    def __init__(self, parents):
        self.shape = parents.shape
        self.device_indices = parents.cuda()
        self.indices = parents.tolist()

    def __getitem__(self, key):
        return self.device_indices[key] if isinstance(key, slice) else self.indices[key]


@torch.inference_mode()
def accelerate_body(body):
    from romp.smpl import lbs
    parents = JointParents(body.parents)
    original = body.forward

    def skin(data):
        verts, joints = lbs(data[:, :11], data[:, 11:], body.v_template,
                            body.shapedirs, body.posedirs, body.J_regressor, parents,
                            body.lbs_weights, dtype=body.dtype)
        return verts, body.vertex_joint_selector(verts, joints), body.faces_tensor

    replay = Replay(skin)
    # Capture before starting any background GPU work.
    dummy = torch.zeros(1, 83, device="cuda")
    for _ in range(4):
        replay(dummy)

    def forward(betas, poses, root_align=False):
        if (root_align or betas.shape != (1, 11) or poses.shape != (1, 72)
                or betas.dtype != dummy.dtype or poses.dtype != dummy.dtype):
            return original(betas, poses, root_align)
        return replay(torch.cat((betas, poses), 1))

    body.forward = forward


def accelerate(processor):
    # DataParallel only adds dispatch overhead for this single GPU worker.
    bev = processor.smpl_regressor.regressor_model
    if isinstance(bev.model, torch.nn.DataParallel):
        bev.model = bev.model.module
    # ROMP uses the parent indices as a Python list index per joint. Keeping
    # those tiny constants on the host avoids a blocking GPU read per joint.
    for body in (bev.smpl_parser.smpl_model, bev.smpl_parser.smil_model):
        body.parents = body.parents.cpu()
    accelerate_body(bev.smpl_parser.smpl_model)
    densepose = processor.densepose_extractor.predictor.model
    from VITON.trt_engine import load
    bev.model.backbone.forward = load("bev") or Replay(bev.model.backbone.forward)
    bev.model.coarse2fine_localization = Replay(bev.model.coarse2fine_localization)
    processor.dense_replay = accelerate_densepose(densepose)
    processor.pose_stream = torch.cuda.Stream()
    processor.pose_pool = ThreadPoolExecutor(max_workers=1)

