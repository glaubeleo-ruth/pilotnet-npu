# CNN Model Research — which model fits this project

Date: 2026-10-03. Scope: choose the CNN for camera → steering regression on the Telechips AI-G NPU (see `Team_Project_Summary.md`). Priority assumed: a simple model that drives, plus one larger model for comparison only.

## Recommendation

1. **Driving model: PilotNet-style CNN** (about 250 thousand parameters), trained from scratch.
2. **Comparison model: MobileNetV2 1.0 backbone + one-output regression head**, ImageNet-pretrained.

PilotNet is the smallest model with real-road and embedded evidence. MobileNetV2 is the only classification-style backbone I found already compiled and quantised for the TOPST NPU toolchain, so it is the lowest-risk "bigger" model.

## What is publicly known about the Telechips toolchain

Verified from the `topst-development` GitHub organisation (repository listings only; I did not read the READMEs in full):

- `tc-compiled-nn` ships two precompiled networks for TOPST boards: `mobilenetv2_10_quantized` and `yolov8s_quantized`.
- Related repositories exist: `tc-nn-app`, `tc-nn-camera-app`, `libtc-ndnpu`, `ai-edu-kit`, and `TCC807x-Model-Zoo` (the last is for the D5 board family, not the AI-G).

From a third-party survey article (libreyolo.com, not verified against Telechips documents):

- The AI board's SoC is listed as TCC7500 with an advertised 8 TOPS.
- The converter is named TC-NN-Toolkit / Enlight SDK and is said to accept ONNX among other formats.
- The article reports that Ultra-Fast-Lane-Detection conversions failed on unsupported layers, and that compiler and operator documents are often permission-gated.

Not known yet: the supported-operator list, calibration requirements, and whether the AI-G kit in this course uses the same toolkit version. Ask the Telechips mentor for these at the first mentoring session.

## Candidates

Parameter counts for torchvision backbones are for the full ImageNet classifier; replacing the classifier with a one-output head removes most of the classifier's parameters. Compute at 66×200 is my estimate, scaled by pixel count from the 224×224 figure, not a measurement.

| Model | Parameters | Compute at 224×224 | Est. compute at 66×200 | Operations used | Evidence |
|---|---|---|---|---|---|
| PilotNet (DAVE-2) | ~250 K | n/a | ~0.03 G multiply-adds (27 M connections) | Conv, ReLU, flatten, fully connected | Real road (NVIDIA 2016); Raspberry Pi 3 at 22.86 ms per control loop (DeepPicar 2018) |
| J-Net | ~151 K at 320×65 | n/a | similar order to PilotNet | Conv, max pool, flatten, fully connected | Udacity simulator only; desktop GPU latency only |
| MobileNetV3-Small | 2.5 M | 0.06 GFLOPs | ~0.02 GFLOPs | Depthwise conv, hard-swish, squeeze-excite | ImageNet; no TOPST evidence found |
| MobileNetV2 1.0 | 3.5 M | 0.30 GFLOPs | ~0.08 GFLOPs | Conv, depthwise conv, ReLU6, add, global pool, fully connected | ImageNet; precompiled quantised build exists for TOPST |
| ResNet-18 | 11.7 M | 1.81 GFLOPs | ~0.5 GFLOPs | Conv, ReLU, add, max pool, global pool, fully connected | ImageNet; no TOPST evidence found |

## Assessment

**PilotNet — choose as the driving model.**
- Smallest compute, plain operations, fixed input: the least likely to hit an unsupported layer.
- Its capacity suits a dataset of tens of thousands of frames.
- Risk: the flatten-then-fully-connected tail is not confirmed on this NPU. Fallback: replace it with global average pooling and one fully connected layer, the same tail MobileNetV2 uses.
- Use ReLU and BatchNorm (folded at export); do normalisation in preprocessing.

**MobileNetV2 — choose as the comparison model.**
- Its operators are already proven on the toolchain by the precompiled build.
- Pretrained features may generalise better across lighting and scenery than a from-scratch network.
- Risks: about 3 times PilotNet's compute at the same input; depthwise convolutions can lose accuracy under INT8 post-training quantisation; a 66-pixel-high input leaves only a 3×7 final feature map, so try a larger crop such as 96×288 or 128×384.
- With a small dataset, freeze the early layers and fine-tune the rest to limit overfitting.

**J-Net — keep as a fallback only.** It is smaller than PilotNet, but its evidence is one simulator, and its measured latency advantage over PilotNet on the paper's PC was 0.3 ms.

**MobileNetV3-Small — avoid.** Hard-swish and squeeze-excite blocks are common sources of quantisation loss and unsupported-operator problems, and nothing shows them working on this toolchain.

**ResNet-18 — avoid unless the NPU has clear headroom.** It quantises well and uses plain operations, but it has about 45 times PilotNet's parameters, which raises overfitting risk on this dataset and adds latency for no demonstrated driving benefit.

## What to measure

For both chosen models, report in the interim and final reports:

- Test-set steering error (MAE and MSE) in FP32 and in INT8.
- NPU inference latency and end-to-end loop latency (screen to steering input).
- Model size in memory.
- Closed-loop result: time or distance driven without leaving the lane on a road held out from training.

## Open questions for the Telechips mentor

1. Is the supported-operator list available for the AI-G toolkit, and does it include flatten followed by fully connected layers?
2. Does the toolkit take ONNX directly, and which opset?
3. How many calibration images are needed, and in what format?
4. Is the precompiled MobileNetV2 build's source model and conversion script available as a template?

## Sources

- Bojarski et al., "End to End Learning for Self-Driving Cars", arXiv:1604.07316 (2016).
- Bechtel et al., "DeepPicar: A Low-cost Deep Neural Network-based Autonomous Car", arXiv:1712.08644 (2018).
- Kocić, Jovičić, Drndarević, "An End-to-End Deep Neural Network for Autonomous Driving Designed for Embedded Automotive Platforms", Sensors 19(9):2064 (2019).
- torchvision model documentation for MobileNetV2, MobileNetV3-Small and ResNet-18 parameter and GFLOPs figures (recalled, not re-checked today).
- github.com/topst-development (organisation and `tc-compiled-nn` repository listings).
- libreyolo.com, "69 Edge AI NPU Companies" survey article.
