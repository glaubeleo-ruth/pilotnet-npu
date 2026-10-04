"""Named experiments. Each changes one thing against the experiment it is compared with."""
from dataclasses import dataclass

from pilotnet.model import PilotNetConfig


@dataclass(frozen=True)
class Experiment:
    model: PilotNetConfig
    loss: str = "mse"


EXPERIMENTS: dict[str, Experiment] = {
    "baseline": Experiment(PilotNetConfig()),
    "bn": Experiment(PilotNetConfig(use_bn=True)),                        # vs baseline
    "gap": Experiment(PilotNetConfig(use_bn=True, tail="gap")),           # vs bn
    "stack3": Experiment(PilotNetConfig(use_bn=True, in_frames=3)),       # vs bn
    # GAP tail keeps the head size independent of resolution, so this isolates input size (vs gap).
    "res96": Experiment(PilotNetConfig(use_bn=True, tail="gap", input_hw=(96, 288))),
    "huber": Experiment(PilotNetConfig(use_bn=True), loss="huber"),       # vs bn
    "weighted": Experiment(PilotNetConfig(use_bn=True), loss="weighted_mse"),  # vs bn
    # The two changes that helped on their own, combined (vs stack3 and vs huber).
    "stack3_huber": Experiment(PilotNetConfig(use_bn=True, in_frames=3), loss="huber"),
    # Fallback head in case flatten + FC 1152->100 is a problem on the board (vs stack3_huber).
    "stack3_huber_slim": Experiment(PilotNetConfig(use_bn=True, in_frames=3, tail="slim"), loss="huber"),
}
