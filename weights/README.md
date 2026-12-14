# HuMemSLAM model assets

The repository bundles the source files for the engine builder:

| Path under `weights/` | Purpose |
|---|---|
| `humanSLAM_YOLO_seg.pt` | Fine-tuned YOLO26n-seg landmark detector |
| `resnet50_places365_embed.onnx` | Places365 scene classification and embedding |
| `global_descriptors/eigenplaces_r18_512.onnx` | EigenPlaces 512-D place descriptor |
| `ocr_onnx/PP-OCRv5_mobile_det.onnx` | Text detection |
| `ocr_onnx/en_PP-OCRv5_mobile_rec.onnx` | English text recognition |
| `ocr_onnx/inference.yml` | Recogniser metadata and character dictionary |

Follow the [engine build instructions](../README.md#4-build-the-model-engines-on-the-target-gpu)
to generate the TensorRT engines on your machine.

## YOLO checkpoint provenance

`humanSLAM_YOLO_seg.pt` is the selected checkpoint from the Mapillary Vistas
v2.0 fine-tuning run completed on 4 August 2026. The model detects 21 landmark
classes. Training was configured for up to 75 epochs.

SHA-256:

```text
efdc5c61d87e78d5d346c2de60bd7264a7e6265fff97068172759d4b42338230
```

To verify the checkpoint from the repository root:

```bash
sha256sum weights/humanSLAM_YOLO_seg.pt
```
