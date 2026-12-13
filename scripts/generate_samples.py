"""PixelLab sentetik örneklerini assets/sample_images altına kaydeder."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from src.utils import sample_images


def main() -> None:
    output_dir = PROJECT_ROOT / "assets" / "sample_images"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in sample_images().items():
        safe_name = name.lower().replace(" ", "_").replace("-", "_")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{safe_name}.png"), image)
    print(f"Örnek görüntüler oluşturuldu: {output_dir}")


if __name__ == "__main__":
    main()
