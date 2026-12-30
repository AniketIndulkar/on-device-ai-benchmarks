"""Export ResNet18 to ExecuTorch (.pte) for the XNNPACK CPU backend."""
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.exir import to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from calibration import calibration_images
from common import MODELS, load_trained

SAMPLE = (torch.randn(1, 3, 224, 224),)


def save(model: torch.nn.Module, name: str) -> None:
    program = to_edge_transform_and_lower(
        torch.export.export(model, SAMPLE), partitioner=[XnnpackPartitioner()]
    ).to_executorch()
    (MODELS / name).write_bytes(program.buffer)


def main() -> None:
    model = load_trained()
    save(model, "resnet18_fp32.pte")

    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(torch.export.export(model, SAMPLE).module(), quantizer)
    with torch.no_grad():
        for x in calibration_images():
            prepared(x)
    save(convert_pt2e(prepared), "resnet18_int8.pte")


if __name__ == "__main__":
    main()
