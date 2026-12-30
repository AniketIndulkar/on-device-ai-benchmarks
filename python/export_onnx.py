"""Export ResNet18 to ONNX, plus a statically quantized 8-bit version."""
import torch
from onnxruntime.quantization import CalibrationDataReader, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from calibration import calibration_images
from common import MODELS, load_trained


class Reader(CalibrationDataReader):
    def __init__(self, images: list) -> None:
        self.batches = iter([{"input": x.numpy()} for x in images])

    def get_next(self):
        return next(self.batches, None)


def main() -> None:
    fp32, prep, int8 = (str(MODELS / f"resnet18_{n}.onnx") for n in ("fp32", "prep", "int8"))
    torch.onnx.export(
        load_trained(), (torch.randn(1, 3, 224, 224),), fp32,
        dynamo=True, external_data=False, input_names=["input"], output_names=["logits"],
    )
    quant_pre_process(fp32, prep)
    quantize_static(prep, int8, Reader(calibration_images()), per_channel=True)
    (MODELS / "resnet18_prep.onnx").unlink()


if __name__ == "__main__":
    main()
