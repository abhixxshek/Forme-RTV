"""Build fixed 512px engines on the target GPU. Run with the mirror Python."""
import mirror_worker as m
from VITON.trt_engine import Engine, directory
from VITON.viton_upperbody import make_pix2pix_model
import tensorrt_bindings as trt
import torch
import time
import sys
import gc


def build(model, data, name):
    path = directory / (name + ".plan")
    if path.exists():
        return
    print("Exporting", name, flush=True)
    onnx = path.with_suffix(".onnx")
    torch.onnx.export(model, data, str(onnx), opset_version=17,
                      input_names=["input"], output_names=["output"])
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.builder_optimization_level = 2
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    if name.startswith("fpn32_"):
        config.clear_flag(trt.BuilderFlag.TF32)
    else:
        config.set_flag(trt.BuilderFlag.FP16)
    cache_file = directory / "timing.cache"
    cache = config.create_timing_cache(cache_file.read_bytes() if cache_file.exists() else b"")
    config.set_timing_cache(cache, False)
    print("Building", name, flush=True)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Engine build failed")
    cache_file.write_bytes(config.get_timing_cache().serialize())
    runner = Engine(bytes(plan))
    expected = model(data)
    actual = runner(data)
    diff = (expected.float()-actual.float()).abs()
    print(name, "mean absolute difference", diff.mean().item(), "max", diff.max().item())
    if not torch.isfinite(diff).all() or diff.mean() > .02:
        raise RuntimeError("Engine quality check failed")
    for op in (model, runner):
        for _ in range(4):
            op(data)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(30):
            op(data)
        torch.cuda.synchronize()
        print(name, type(op).__name__, (time.perf_counter()-start)*1000/30, "ms")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(plan)
    temp.replace(path)
    onnx.unlink()


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(7)
    directory.mkdir(exist_ok=True)
    with torch.no_grad():
        for code in sys.argv[1:] or [*m.CODES, "bev"]:
            if code.startswith(("fpn_", "fpn32_")):
                from model.DensePose.densepose_extractor import DensePoseExtractor
                from VITON.pyramid import Pyramid
                h,w = map(int, code.split("_")[1].split("x"))
                net = Pyramid(DensePoseExtractor().predictor.model.backbone).eval()
                build(net, torch.rand(1,3,h,w,device="cuda")*255-115, code)
                del net
                continue
            if code == "bev":
                from SMPL.smpl_regressor import SMPL_Regressor
                backbone = SMPL_Regressor().regressor_model.model.module.backbone
                build(backbone.eval(), torch.rand(1,512,512,3,device="cuda")*255, code)
                continue
            name = m.NAMES[m.CODES.index(code)]
            with torch.device("meta"):
                model = make_pix2pix_model(name, 6, 4)
            model = model.netG.eval().half().cuda()
            torch.backends.cudnn.benchmark = False
            build(model, torch.rand(1,6,512,512,device="cuda",dtype=torch.float16)*2-1, code)
            del model
            gc.collect()
            torch.cuda.empty_cache()
