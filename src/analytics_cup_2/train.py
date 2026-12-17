from __future__ import annotations

from lightning.pytorch.cli import LightningCLI

from analytics_cup_2.datamodule import OrientationDataModule
from analytics_cup_2.model import OrientationLightning


def main() -> None:
    LightningCLI(OrientationLightning, OrientationDataModule)


if __name__ == "__main__":
    main()
