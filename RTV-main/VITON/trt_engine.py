"""Static, batch-one TensorRT engines for the Windows mirror."""
from pathlib import Path
import os
import sys
import logging
import torch

directory = Path(__file__).resolve().parents[1] / "models" / "engines"
if os.name == "nt":
    libs = Path(sys.prefix) / "Lib/site-packages/tensorrt_libs"
    if libs.exists():
        dll_path = os.add_dll_directory(str(libs))
        os.environ["PATH"] = str(libs) + os.pathsep + os.environ["PATH"]


class Engine:
    def __init__(self, plan):
        import tensorrt_bindings as trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()
        self.input_shape = tuple(self.engine.get_tensor_shape("input"))
        self.input_type = torch.float16 if self.engine.get_tensor_dtype("input") == trt.float16 else torch.float32
        self.shape = tuple(self.engine.get_tensor_shape("output"))
        self.dtype = torch.float16 if self.engine.get_tensor_dtype("output") == trt.float16 else torch.float32

    def __call__(self, tensor):
        if not tensor.is_cuda or tuple(tensor.shape) != self.input_shape or tensor.dtype != self.input_type:
            raise ValueError("Unexpected input shape, device or precision for the TensorRT engine")
        data = tensor.contiguous()
        result = torch.empty(self.shape, device=data.device, dtype=self.dtype)
        self.context.set_tensor_address("input", data.data_ptr())
        self.context.set_tensor_address("output", result.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return result


def load(name):
    path = directory / (name + ".plan")
    if path.exists() and os.getenv("RTV_TRT", "1") != "0":
        try:
            return Engine(path.read_bytes())
        except Exception:
            logging.exception("Cannot load %s, using PyTorch", name)
    return None

