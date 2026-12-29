import os
import threading

import numpy as np
import cv2

import util.util
from options.test_options import TestOptions
from model.pix2pixHD.models import create_model
import util.util as util
import torch
from util.multithread_video_loader import MultithreadVideoLoader
from util.image2video import Image2VideoWriter
from SMPL.smpl_regressor import SMPL_Regressor
import glm
from OffscreenRenderer.flat_renderer import FlatRenderer
from util.image_warp import zoom_in, zoom_out, shift_image_right, shift_image_down, rotate_image
from util.image_process import blur_image
#from composition.short_sleeve_composition import ShortSleeveComposer
from model.DensePose.densepose_extractor import DensePoseExtractor
import time

from SMPL.upperbody_smpl.UpperBody import UpperBodySMPL
from tqdm import tqdm
from composition.naive_overlay import naive_overlay, naive_overlay_alpha
from util.densepose_util import IUV2UpperBodyImg, IUV2TorsoLeg, IUV2SDP
from threading import Thread


def make_pix2pix_model(name, input_nc, output_nc=3, model_name='pix2pixHD',ckpt_dir=None):
    opt = TestOptions().parse(save=False, use_default=True, show_info=False)
    opt.nThreads = 1  # test code only supports nThreads = 1
    opt.batchSize = 1  # test code only supports batchSize = 1
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True  # no flip
    opt.name = name
    opt.input_nc = input_nc
    opt.output_nc = output_nc
    opt.isTrain = False
    opt.model = model_name
    if ckpt_dir is None:
        opt.checkpoints_dir='./rtv_ckpts'
    else:
        opt.checkpoints_dir=ckpt_dir
    opt.gpu_ids=''#load to cpu
    model = create_model(opt)
    # print(model)
    return model


class FrameProcessor:
    def __init__(self, garment_name_list,ckpt_dir=None, preload=True):
        self.smpl_regressor = SMPL_Regressor(use_bev=True)
        self.viton_model = None
        self.engine = None
        self.pose_pool = None
        self.pose_shape = None
        self.ckpt_dir = ckpt_dir
        self.densepose_extractor = DensePoseExtractor()
        self.upper_body = UpperBodySMPL()
        self.garment_name_list = garment_name_list#[2, 3, 17, 18, 22]
        self.viton_model_list = [None for i in range(len(self.garment_name_list))]
        self.lock = threading.Lock()

        if preload:
            self.load_all = Thread(target=self.load_all_models, daemon=True)
            self.load_all.start()

    def load_all_models(self):
        for i, garment_name in enumerate(self.garment_name_list):
            new_model = make_pix2pix_model(garment_name, 6, output_nc=4,ckpt_dir=self.ckpt_dir)
            if self.viton_model_list[i] is None:
                self.viton_model_list[i]= new_model

    def load_one_models(self, garment_name):
        new_model = make_pix2pix_model(garment_name, 6, output_nc=4,ckpt_dir=self.ckpt_dir)
        id = self.garment_name_list.index(garment_name)
        if self.viton_model_list[id] is None:
            self.viton_model_list[id]= new_model

    def switch_to_target_garment(self,garment_id):
        with self.lock:
            model = None
            if garment_id >= 0:
                if self.viton_model_list[garment_id] is None:
                    self.load_one_models(self.garment_name_list[garment_id])
                model = self.viton_model_list[garment_id]
            if model is self.viton_model:
                return
            if model is not None:
                model.to('cuda:0').eval()
            if self.viton_model is not None:
                self.viton_model.cpu()
            self.viton_model = model


    def set_target_garment(self, target_id):
        #new_model = make_pix2pix_model(ckpt_dict[target_id], 6, output_nc=4)
        #self.viton_model = self.viton_model_list[target_id]
        t = Thread(target=self.switch_to_target_garment, args=(target_id,))
        t.daemon = True
        t.start()

    @torch.inference_mode()
    def dense_frame(self, image):
        with torch.cuda.stream(self.pose_stream):
            return self.densepose_extractor.get_IUV(image, isRGB=False)

    def __call__(self, input_frame, *, transparent=False):
        if self.viton_model is None and self.engine is None:
            return input_frame

        prepared = self.prepare(input_frame)
        if prepared is None:
            return input_frame
        return self.compose(input_frame, *prepared, 512, transparent)

    def prepare(self, raw_image, with_depth=False):
        """Return host-owned pose maps safe to consume on a second stream."""

        # Capture graphs serially on startup and after a camera size change.
        # Once ready, both networks consume the same immutable camera frame.
        future = None
        if self.pose_pool and self.pose_shape == raw_image.shape:
            future = self.pose_pool.submit(self.dense_frame, raw_image)
        try:
            geometry = self.body_frame(raw_image, 512, with_depth)
        finally:
            if future is not None:
                raw_IUV = future.result()
        if geometry is None:
            return None
        if future is None:
            raw_IUV = self.densepose_extractor.get_IUV(raw_image, isRGB=False)
            if self.pose_pool:
                graph = self.dense_replay
                self.pose_shape = raw_image.shape if graph.graph is not None else None
        if raw_IUV is None:
            return None
        return (raw_IUV, *geometry)

    def body_frame(self, raw_image, resolution, with_depth=False):
        smpl_data = self.smpl_regressor.forward(raw_image, True, size=1.45,
                                                roi_img_size=resolution)
        if len(smpl_data) < 3:
            return None
        smpl_param, trans2roi, inv_trans2roi = smpl_data

        if smpl_param is None:
            return None
        if 'mirror_index' in smpl_param:
            who = smpl_param['mirror_index']
            vertices = (smpl_param['verts'][who] + smpl_param['cam_trans'][who]).cpu().numpy()
            vertices[:, 2] *= -1
        else:
            vertices = SMPL_Regressor.get_raw_verts(smpl_param)
        vertices = torch.from_numpy(vertices).unsqueeze(0)

        height = raw_image.shape[0]
        width = raw_image.shape[1]

        v = vertices

        body = getattr(self, "full_body", None)
        if body is not None:
            trans2roi, inv_trans2roi = self.smpl_regressor.get_fullbody_trans2roi(
                smpl_param, s=1.4, new_h=576, new_w=432)
        raw_vm = (body or self.upper_body).render(v[0], height=height, width=width)

        if with_depth:
            return raw_vm, trans2roi, inv_trans2roi, smpl_param['mirror_joints']
        return raw_vm, trans2roi, inv_trans2roi

    def compose(self, input_frame, raw_IUV, raw_vm, trans2roi, inv_trans2roi, resolution, transparent, refine=False):
        raw_image = input_frame
        height, width = raw_image.shape[:2]
        dpi_img = IUV2SDP(raw_IUV)
        roi_dpi_img = cv2.warpAffine(dpi_img, trans2roi, (resolution, resolution), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0))

        roi_vm = cv2.warpAffine(raw_vm, trans2roi, (resolution, resolution), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))

        device = "cuda:0"
        vm = torch.from_numpy(roi_vm).to(device).flip(2)
        dp = torch.from_numpy(roi_dpi_img).to(device)
        inputs = torch.cat((vm, dp), dim=2).permute(2, 0, 1).unsqueeze(0)
        inputs = inputs.float().div_(255).mul_(2).sub_(1)
        with self.lock, torch.no_grad():
            if self.engine is not None:
                target_tensor = self.engine(inputs.half()).float()
            elif self.viton_model is not None:
                params = next(self.viton_model.parameters())
                target_tensor = self.viton_model.forward(inputs.to(params)).float()
            else:
                return input_frame
        colors = target_tensor[0, :3].flip(0).add_(1).mul_(127.5)
        alpha = target_tensor[0, 3:4].mul(255)
        rgba = torch.cat((colors, alpha)).clamp_(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()

        garment = cv2.warpAffine(rgba, inv_trans2roi, (width, height))
        raw_target_img = garment[:, :, :3]
        raw_alpha = garment[:, :, 3]
        if transparent:
            if refine == "deferred":
                return garment
            if refine:
                from VITON.matte import refine_garment
                return refine_garment(garment, raw_IUV)
            mask = cv2.erode((raw_alpha > 128).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
            mask = cv2.GaussianBlur(mask, (3, 3), 0)
            garment[:, :, 3] = mask
            return cv2.copyTo(garment, mask)
        composed_img = naive_overlay_alpha(raw_image, raw_target_img, raw_alpha)
        return composed_img
