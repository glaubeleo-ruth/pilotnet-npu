# Team Project Summary — NPU기반 AI 추론 및 응용

Source: `Lectures/Overview.pdf` (admin slides pp. 5–12, project slides pp. 52–71). The ML background slides (pp. 13–51) were only skimmed by title. The overfitting section is my own analysis, not slide content.

## What it is

A WE-Meet project (university–industry, credit-bearing) mentored by **Telechips**.

- **Topic:** NPU 기반 Vision AI 자율주행 제어 시스템 개발 — an NPU-based vision AI system that drives a vehicle in a simulator.
- **Team size:** 3 or more people.
- **Simulator:** Euro Truck Simulator 2 (free Demo on Steam).

## What you build

A real-time closed loop:

1. The simulator shows the road on a monitor.
2. A camera pointed at the screen captures frames (MIPI CSI into the AI board).
3. Frames are preprocessed (ROI, resize, normalisation).
4. A CNN regression model on the NPU predicts the steering value.
5. The steering value is converted into a control command.
6. An RP2040 HID module emulates a joystick, steering the truck in the simulator.

## Hardware (kit provided)

| Part | Role |
|---|---|
| AI-G (TOPST-AI) | NPU vision inference board |
| D3-G (TOPST-D3) | Central control board; drives the cluster/dashboard display; linked to the AI board over Ethernet |
| RP2040 HID module | Receives commands over serial from the D3-G and sends steering input to the simulator PC |
| Peripherals | Camera module, touch display, portable monitor, battery pack, mounts, breadboard, cables |

The slide notes the kit contents may change.

## Work stages

Problem definition → data collection (driving in the simulator) → dataset construction → model design → training → validation → real-time inference → final demo.

## Model path to the NPU

Train in PyTorch/TensorFlow → convert to ONNX and verify → check supported ops → calibration → INT8 quantisation → NPU compile → deploy.

The slides stress comparing the original FP32 model against the NPU INT8 model on latency, memory and accuracy.

## Data points the slides call out

- Each sample is a frame plus a steering label, and the two must be time-synchronised.
- Steering data is skewed towards straight driving.
- Collect recovery driving as well as normal driving.
- Split 70/15/15 into train/validation/test; the loss is MSE.

## Schedule

| Date | Milestone |
|---|---|
| 9/25 | Team formation |
| 10/2 | WSL/Linux basics, kit setup |
| 10/16 | WE-Meet project starts (Telechips lectures begin) |
| 10/23 | Mentoring report 1 |
| 10/30 | Mentoring report 2 |
| 11/6 – 11/20 | End-to-end demo system, steering model, pipeline optimisation |
| 11/27 | Team progress presentation, interim report due |
| 12/4 | Telechips mentoring, mentoring report 3 |
| 12/11 | Issue tracking and review |
| 12/18 | Final presentation, demo, performance evaluation, final report due |

## Grading

| Item | Weight |
|---|---|
| Mentoring reports 1/2/3 | 30% |
| Project result performance / demo | 30% |
| Final report | 20% |
| Interim report | 10% |
| Attendance | 10% |

## Reports

- **Mentoring reports** are per team, about one page, in the fixed WE-Meet form. Only real-time mentoring counts (offline, online such as Zoom, or mixed); written Q&A by email or text does not.
- **Interim and final reports** are free-form. They may be used for selecting outstanding teams.

## Before the project starts

- Create a personal Steam account, install the ETS2 Demo and confirm it runs.
- Get comfortable with the basics: creating a profile, start/stop, steering, accelerator/brake, changing camera view.
- Practise holding a lane on straight and curved roads.

## Overfitting risks

Overfitting is a real risk in this project, mostly in forms that a low validation loss will not reveal. The slides address it only indirectly, through the 70/15/15 split, the straight-driving skew and the recovery-driving data.

| Risk | What happens | Defence |
|---|---|---|
| Leaky validation split | Consecutive frames are nearly identical, so a random per-frame split puts near-duplicates in both train and validation. Validation loss looks excellent while the model has memorised the footage. | Split by driving session or road segment. |
| Straight-driving bias | Most frames have a steering value near zero, so a model that always outputs "straight" gets a low MSE. | Downsample straight frames or weight curves more heavily. |
| Good offline loss, bad driving | The model only sees a human's well-centred driving, so once it drifts in closed loop it is in states it never trained on, and errors compound. | Collect recovery-driving data. |
| Memorising the scenery | With a small dataset from the ETS2 Demo's limited map, the model can key on landmarks, time of day or weather instead of lane geometry. | Vary routes and conditions; crop to a road ROI. |
| Overfitting to the camera setup | The camera films a monitor, so the model can latch onto one camera position, screen brightness, glare or the dashboard. If the mount moves before the demo, performance can collapse. | Fix the mount firmly; augment with small shifts, rotations and brightness changes. |

Two further defences:

- **Keep the model small.** A compact CNN suits both the limited data and the NPU. Add early stopping on validation loss, and weight decay or dropout if needed.
- **Judge by driving.** The closed-loop test on a road held out from training is the real metric (for example, how long it holds the lane), rather than test MSE.

Caution on augmentation: do not use horizontal flips unless you also negate the steering label, and even then lane-position cues (driving on the right) become inconsistent.
