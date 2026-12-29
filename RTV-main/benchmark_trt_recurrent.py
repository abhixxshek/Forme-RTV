"""Build and benchmark full-resolution TensorRT inference with explicit ConvLSTM state."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from benchmark_recurrent import Streaming
from train_full import ROOT, DEST
from train_take import Windows, np, torch
from model.pix2pixHD.networks import RNNGenerator, get_norm_layer
import tensorrt_bindings as trt

INPUTS = ['input', 'h0', 'c0', 'h1', 'c1']
OUTPUTS = ['rgba', 'next_h0', 'next_c0', 'next_h1', 'next_c1']
STATE_SHAPE = (1, 128, 288, 216)


class RecurrentStep(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, image, h0, c0, h1, c1):
        code = self.generator.model_e(image)
        hidden0, cell0 = self.generator.rnn_model.cells[0](code, h0, c0)
        hidden1, cell1 = self.generator.rnn_model.cells[1](hidden0, h1, c1)
        return self.generator.model_d(hidden1), hidden0, cell0, hidden1, cell1


def export(generator, onnx_path):
    args = [torch.zeros(1, 6, 576, 432)]
    args.extend(torch.zeros(STATE_SHAPE) for _ in range(4))
    torch.onnx.export(RecurrentStep(generator), tuple(args), str(onnx_path),
                      input_names=INPUTS, output_names=OUTPUTS, opset_version=17, dynamo=False)


def build(onnx_path, plan_path, level):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = level
    # Reuse measured tactics across garment weights on this GPU and TRT version.
    cache_dir=Path('checkpoints/trt_timing')
    cache_dir.mkdir(parents=True,exist_ok=True)
    device=torch.cuda.get_device_name().replace(' ','_')
    cache_path=cache_dir/f'{device}-{trt.__version__}-l{level}.cache'
    cache=config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b'')
    if not config.set_timing_cache(cache,False):
        config.set_timing_cache(config.create_timing_cache(b''),False)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    print('Building TensorRT FP16', trt.__version__, flush=True)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT could not build the recurrent engine')
    import os
    cache_tmp=cache_path.with_suffix(f'.{os.getpid()}.tmp')
    cache_tmp.write_bytes(bytes(config.get_timing_cache().serialize()))
    cache_tmp.replace(cache_path)
    temp = plan_path.with_suffix('.tmp')
    temp.write_bytes(plan)
    temp.replace(plan_path)


class RecurrentEngine:
    def __init__(self, plan, inputs=INPUTS, outputs=OUTPUTS):
        self.inputs,self.outputs = inputs,outputs
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError('Could not deserialize the recurrent engine')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('Could not allocate the TensorRT execution context')
        self.buffers = {}
        for name in inputs + outputs:
            dtype = {trt.float16:torch.float16, trt.float32:torch.float32}[self.engine.get_tensor_dtype(name)]
            shape = tuple(self.engine.get_tensor_shape(name))
            tensor = self.buffers[name] = torch.zeros(shape, device='cuda', dtype=dtype)
            self.context.set_tensor_address(name, tensor.data_ptr())
        self.graph = None
        self.replay_step()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.replay_step()
        stream.synchronize()
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.replay_step()
            self.graph = graph
        except RuntimeError as error:
            print('Using TensorRT stream execution', error, flush=True)
        self.reset()

    def replay_step(self):
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT enqueue failed')
        for current, updated in zip(self.inputs[1:], self.outputs[1:]):
            if updated == 'next_'+current:
                self.buffers[current].copy_(self.buffers[updated])

    def reset(self):
        for name in self.inputs[1:]:
            self.buffers[name].zero_()

    def __call__(self, image):
        self.buffers['input'].copy_(image)
        if self.graph is None:
            self.replay_step()
        else:
            self.graph.replay()
        return self.buffers['rgba']


def measure(label, renderer, samples):
    # Exercise initial kernels and allocations outside the steady-state window.
    renderer.reset()
    for _,inputs,_ in samples[:3]:
        renderer(inputs.cuda())
    renderer.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    predictions = []
    previous = -2
    for frame, inputs, _ in samples:
        if frame != previous + 1:
            renderer.reset()
        previous = frame
        predictions.append(renderer(inputs.cuda()).float().cpu())
    fps = len(samples)/(time.perf_counter()-start)
    predictions = torch.cat(predictions)
    if not torch.isfinite(predictions).all():
        raise RuntimeError('Nonfinite recurrent output')
    truth = torch.cat([target for _, _, target in samples])[:, 3] > 0
    alpha = predictions[:, 3] > 0
    print(label, 'transfer-inclusive neural FPS', round(fps, 2),
          'mask IoU', round((truth & alpha).sum().item()/(truth | alpha).sum().item(), 4), flush=True)
    staged = [(frame, inputs.to(device='cuda', dtype=torch.float16)) for frame, inputs, _ in samples]
    laps = []
    for _ in range(3):
        previous = -2
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(staged)+1)]
        events[0].record()
        for i, (frame, inputs) in enumerate(staged):
            if frame != previous + 1:
                renderer.reset()
            previous = frame
            renderer(inputs)
            events[i+1].record()
        events[-1].synchronize()
        laps.extend(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    print(label, 'GPU-resident neural FPS', round(1000/np.mean(laps), 2),
          'p95 ms', round(np.percentile(laps, 95), 2), 'frames', len(samples), flush=True)
    return predictions, fps, 1000/np.mean(laps)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--export-only', action='store_true')
    parser.add_argument('--start', type=int, default=1920)
    parser.add_argument('--count', type=int, default=96)
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--compare-level5', action='store_true',
                        help='Also build level 5 if a valid engine is below the target')
    parser.add_argument('--skip-video', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = args.checkpoint
    onnx_path = checkpoint.with_suffix('.onnx')
    generator = RNNGenerator(6, 4, 64, 4, 9, get_norm_layer('instance')).eval()
    generator.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    if not onnx_path.exists():
        temporary = onnx_path.with_suffix('.tmp.onnx')
        export(generator, temporary)
        temporary.replace(onnx_path)
        print('Exported', onnx_path, flush=True)
    if args.export_only:
        return
    dataset = Windows(ROOT, 1)
    samples = [(window[0], *dataset[i]) for i, window in enumerate(dataset.windows)
               if args.start <= window[0] < args.start + args.count]
    if len(samples) < 8:
        raise RuntimeError('Need at least eight preprocessed test frames')
    ref, _, _ = measure('PyTorch FP16', Streaming(generator.half().cuda()), samples)
    del generator
    torch.cuda.empty_cache()
    best = None
    for level in dict.fromkeys((args.level, 5)):
        plan_path = checkpoint.with_suffix(f'.l{level}.plan')
        try:
            if not plan_path.exists():
                build(onnx_path, plan_path, level)
            with torch.cuda.stream(torch.cuda.Stream()):
                result, fps, gpu_fps = measure(f'TensorRT FP16 level {level}',
                                               RecurrentEngine(plan_path.read_bytes()), samples)
        except RuntimeError as error:
            print('Level', level, 'failed:', error, flush=True)
            torch.cuda.empty_cache()
            continue
        mean = (ref-result).abs().mean().item()
        alpha_diff = ((ref[:, 3] > 0) != (result[:, 3] > 0)).float().mean().item()
        print('Recurrent RGBA MAE', mean, 'alpha classification disagreement', alpha_diff, flush=True)
        if mean > .01 or alpha_diff > .01:
            del result
            continue
        if best is None or fps > best[0]:
            best = (fps, gpu_fps, plan_path)
            from train_take import cv2
            def composite(tensor):
                alpha = ((tensor[3:4]+1)*.5).clamp(0,1)
                rgb = (tensor[:3]+1)*127.5*alpha + 128*(1-alpha)
                return rgb.permute(1,2,0).clamp(0,255).byte().numpy()[:,:,::-1]
            rows = [np.hstack((composite(samples[i][2][0]),composite(result[i])))
                    for i in np.linspace(0,len(samples)-1,3,dtype=int)]
            if not cv2.imwrite(str(checkpoint.with_suffix('.validation.jpg')), np.vstack(rows)):
                raise IOError('Cannot save validation preview')
        del result
        if fps >= 30 or (checkpoint.parent.parent.name=='pretrained' and not args.compare_level5):
            break
    if best is None:
        raise RuntimeError('No TensorRT engine passed recurrent output parity')
    print('Selected', best[2], 'transfer-inclusive neural FPS', round(best[0],2),
          'GPU-resident neural FPS', round(best[1],2), flush=True)
    import json
    checkpoint.with_suffix('.result.json').write_text(json.dumps(dict(
        plan=best[2].name, fps=float(best[0]), gpu_fps=float(best[1]))))
    if not args.skip_video and args.start == 1920:
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, '-u', 'benchmark_video.py', '--plan', str(best[2])],
                       check=True)


if __name__ == '__main__':
    main()
