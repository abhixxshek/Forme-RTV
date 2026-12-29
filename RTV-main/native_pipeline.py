"""Native RTV pipeline. Only the synthesis thread owns the garment engine."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import mirror_worker as rtv
from mirror_worker import torch
import glfw
from native_blouse import Blouse, CODE, PLAN, PoseTracker, recurrent_model
import cv2
import os
from live_fabric import motion_risk, solid_interior,support_cloth,visible_top

class Catalog(list):
    def __contains__(self, code):
        return super().__contains__(code) or bool(recurrent_model(code))

MODELS = Catalog(rtv.CODES + ([CODE] if PLAN.exists() else []))
from VITON.human_parse import HumanParser, replace_clothing
from VITON.matte import refine_garment
from student_detail import add_detail, guard_sleeves, fabric_shading

class TrackedLabels:
    """Resample a measured segmentation directly, never a previously warped one."""
    def __init__(self,anchor,mapping):
        self.anchor=anchor
        self.mapping=mapping

    def result(self):
        if self.mapping is False:
            return self.anchor.result()
        return cv2.remap(self.anchor.result(),self.mapping,None,cv2.INTER_NEAREST)


class Pipeline:
    def __init__(self, processor, refine=True):
        self.processor = processor
        self.refine = refine
        processor.smpl_regressor.regressor_model.joints_only_projection = True
        self.parser = HumanParser() if refine else None
        # Finish the visible frame before more speculative pose work.
        self.render_stream = torch.cuda.Stream(priority=-1)
        self.body_stream = torch.cuda.Stream()
        self.blouse = None  # Load the selected plan only, including the smaller student.
        self.body_stream.wait_stream(torch.cuda.current_stream())
        self.render_stream.wait_stream(torch.cuda.current_stream())

    @torch.inference_mode()
    def synthesize(self, packet, prepared):
        frame_id, timestamp, code, image = packet
        with torch.cuda.stream(self.render_stream):
            if self.blouse:
                if recurrent_model(code) and prepared is not None:
                    layer=self.blouse.render(image, prepared, timestamp)
                    # Keep fit history on the same worker as the recurrent state.
                    # This overlaps fabric mapping with the previous frame's matte.
                    if self.parser and code.startswith('live_'):
                        self.blouse.engine.fit(layer,prepared[0][:,:,0],prepared[4])
                    return layer
                self.blouse.last = None
            if prepared is not None:
                rtv.select_garment(code)
                return self.processor.compose(image, *prepared[:4], 512, True,
                                              refine="deferred" if self.refine else False)

    def finish(self, packet, prepared, parsing, rendered, deliver):
        frame_id, timestamp, code, image = packet
        garment = rendered.result()
        if garment is not None and parsing is not None:
            labels=parsing.result()
            short_upload=code.startswith('live_') and self.blouse.engine.short
            if code.startswith('live_'):
                support_cloth(garment,prepared[0][:,:,0],labels,prepared[4],short_upload)
            if code.startswith(('student_','live_')):
                guard_sleeves(garment,prepared[0],labels,short_upload or code in ('student_jersey','student_ruffle'),prepared[4],tint_blue=code=='student_jersey')
            garment = refine_garment(garment, prepared[0])
            if code.startswith('live_'):
                solid_interior(garment[:,:,3])
            model = recurrent_model(code)
            style = ('lab_studio' if short_upload or model[1]=='short' else CODE) if model else code
            replace_clothing(garment, prepared[0], prepared[4], labels, style,
                             fitted_long=code in ('student_onyx','student_ivory') or (code.startswith('live_') and not short_upload))
            if code.startswith(('student_','jin_','lab_','live_')):
                fabric_shading(garment,image,prepared[0][:,:,0],labels)
            if model and code in ('student_rose','student_jersey'):
                add_detail(garment,prepared[0],prepared[4],model[0])
            if model and not code.startswith('live_'):
                alpha = garment[:,:,3]
                smooth = cv2.GaussianBlur(alpha, (3,3), .8)
                alpha[:] = cv2.min(smooth, alpha)
            if code.startswith('live_') and not visible_top(garment[:,:,3],prepared[4]):
                garment=None
        deliver((frame_id, timestamp, code, image, garment, perf_counter()))

    @torch.inference_mode()
    def run(self, packets, deliver, serial=False, replay_fps=None):
        renderer = self.processor.upper_body.flat_render
        glfw.make_context_current(renderer.opengl_context)
        try:
            with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="garment") as pool,
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="matte") as finish_pool,
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="parser") as parse_pool):
                pending = []
                def flush(keep=0):
                    while len(pending)>keep:
                        pending.pop(0).result()
                tracker = PoseTracker()
                anchor_parse=None
                last_code = None
                prior_arms=None
                risk_until=-1
                motion_counts=[0,0,0,0]
                if self.blouse:
                    self.blouse.last = None
                for packet in packets:
                    _, _, code, image = packet
                    model = recurrent_model(code)
                    if code!=last_code or self.processor.pose_shape!=image.shape:
                        flush()
                    if model and (not self.blouse or self.blouse.plan != model[0]):
                        flush()
                        with torch.cuda.stream(self.render_stream):
                            self.blouse = Blouse(self.processor, model[0])
                    if model and code.startswith('live_') and self.blouse.selected!=code:
                        flush()
                        with torch.cuda.stream(self.render_stream):
                            self.blouse.engine.select(code)
                            self.blouse.selected=code
                            self.blouse.last=None
                    student=bool(code and code.startswith(('student_','jin_','lab_','rtv_','live_')))
                    timecode = packet[0]/replay_fps if replay_fps else packet[1]
                    parsing = parse_pool.submit(self.parser, image) if self.parser and code in MODELS and not student else None
                    def refresh():
                        nonlocal parsing,anchor_parse
                        anchor_parse=parsing=parse_pool.submit(self.parser,image)
                    with torch.cuda.stream(self.body_stream):
                        self.processor.full_body = self.blouse.body if model else None
                        self.processor.smpl_regressor.regressor_model.fix_body = bool(model)
                        if code != last_code:
                            tracker.anchor = None
                            prior_arms=None
                            risk_until=-1
                            last_code = code
                        if code in MODELS:
                            prepared = tracker.prepare(self.processor, image, timecode,refresh if student and self.parser else None)
                        else:
                            prepared = None
                    if self.parser and student and prepared is not None:
                        if tracker.mapping is not None and anchor_parse is not None:
                            parsing=TrackedLabels(anchor_parse,tracker.mapping)
                    if prepared is None and parsing is not None:
                        parsing.cancel()
                    render_packet = (packet[0], packet[0]/replay_fps, code, image) if replay_fps else packet
                    if prepared is not None and code.startswith('live_'):
                        joints=prepared[4]
                        cross,side,fast=motion_risk(joints,prior_arms)
                        prior_arms=joints[16:22,:2].copy()
                        if cross or side:risk_until=timecode+.09
                        for n,flag in enumerate((True,cross,side,fast)):
                            motion_counts[n]+=int(flag)
                    else:
                        prior_arms=None
                    # The next pose refresh can overlap the previous matte.
                    # Preserve delivery order and bound work on slow frames.
                    overlap=bool(not serial and code and code.startswith('live_') and self.blouse
                                 and timecode>risk_until
                                 and os.getenv('FORME_LOW_LATENCY')!='1'
                                 and getattr(self.blouse.engine,'adaptive',None))
                    if overlap:flush(1)
                    rendered = pool.submit(self.synthesize, render_packet, prepared)
                    if not overlap:flush()
                    pending.append(finish_pool.submit(self.finish, packet, prepared, parsing, rendered, deliver))
                    if serial:
                        flush()
                flush()
                if motion_counts[0]:
                    print('Pose counts (all, chest, side, rapid)',motion_counts,flush=True)
        finally:
            glfw.make_context_current(None)
