"""Model export for ONNX inference."""

import torch


def export_to_onnx(model, input_shape, output_path, opset_version=14):
    model.eval()
    dummy = torch.randn(*input_shape)
    torch.onnx.export(
        model, dummy, output_path,
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        opset_version=opset_version
    )
    print(f"Exported to {output_path}")
