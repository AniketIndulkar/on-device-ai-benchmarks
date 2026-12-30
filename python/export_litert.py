"""Export ResNet18 to LiteRT: 32-bit, 8-bit weights only, and fully 8-bit."""
import litert_torch
import torch
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import algorithm_manager, qtyping, quantizer, recipe

from calibration import calibration_images
from common import MODELS, load_trained


def main() -> None:
    fp32 = MODELS / "resnet18_fp32.tflite"
    litert_torch.convert(load_trained(), (torch.randn(1, 3, 224, 224),)).export(str(fp32))

    # Weights stored as 8-bit, activations computed on the fly. No calibration.
    dynamic = quantizer.Quantizer(str(fp32), recipe.dynamic_wi8_afp32())
    dynamic.quantize().export_model(str(MODELS / "resnet18_int8_weights.tflite"), overwrite=True)

    # Weights and activations both 8-bit, like the ExecuTorch and ONNX files.
    static = quantizer.Quantizer(str(fp32), recipe.static_wi8_ai8())
    # Keep float input and output, as the other two runtimes do, so the
    # float-to-int8 conversion is part of every runtime's measured time.
    for op in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
        static.update_quantization_recipe(
            ".*", op, algorithm_key=algorithm_manager.AlgorithmName.NO_QUANTIZE)
    signature = Interpreter(str(fp32)).get_signature_list()
    key, spec = next(iter(signature.items()))
    data = {key: [{spec["inputs"][0]: x.numpy()} for x in calibration_images()]}
    static.quantize(static.calibrate(data)).export_model(str(MODELS / "resnet18_int8.tflite"), overwrite=True)


if __name__ == "__main__":
    main()
