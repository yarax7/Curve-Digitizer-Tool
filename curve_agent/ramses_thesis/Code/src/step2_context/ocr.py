"""Text reading for Step 2: surya detection + recognition on a figure crop."""
from dataclasses import dataclass

from PIL import Image

from src.common.net import use_system_certs

TARGET_WIDTH = 1600  # small figures are upscaled so tick labels are large enough to detect


@dataclass
class TextItem:
    text: str
    box: list          # [x0, y0, x1, y1] in the ORIGINAL figure's pixel coordinates
    conf: float = 1.0

    @property
    def cx(self): return (self.box[0] + self.box[2]) / 2
    @property
    def cy(self): return (self.box[1] + self.box[3]) / 2
    @property
    def h(self): return self.box[3] - self.box[1]
    @property
    def w(self): return self.box[2] - self.box[0]


class OcrEngine:
    def __init__(self):
        use_system_certs()
        # surya 0.6.0 predates transformers 4.5x. Two runtime patches (site-packages stay untouched):
        #  1. logging the config instantiates a default SuryaOCRConfig() that needs "encoder"/"decoder"
        #     kwargs and raises KeyError -> print the plain dict instead.
        #  2. _init_weights calls config.get_text_config(), which is ambiguous for this
        #     encoder+decoder config -> return the config itself (initializer_range falls back to 0.02).
        from surya.model.recognition.config import SuryaOCRConfig
        SuryaOCRConfig.to_diff_dict = lambda self: self.to_dict()
        SuryaOCRConfig.get_text_config = lambda self, *a, **k: self

        from surya.model.detection.model import load_model as load_det
        from surya.model.detection.model import load_processor as load_det_proc
        from surya.model.recognition.model import load_model as load_rec
        from surya.model.recognition.processor import load_processor as load_rec_proc
        print("Loading OCR models (surya detection + recognition)...")
        self.det_model, self.det_proc = load_det(), load_det_proc()
        self.rec_model, self.rec_proc = load_rec(), load_rec_proc()

    def _run(self, img):
        from surya.ocr import run_ocr
        return run_ocr([img], [["en"]], self.det_model, self.det_proc, self.rec_model, self.rec_proc)[0]

    def read(self, img: Image.Image, rotate_cw=False):
        """OCR an image, returning TextItems in the coordinates of `img`.
        With rotate_cw, the image is rotated 90 degrees clockwise first so text that reads
        bottom-to-top (typical y-axis labels) becomes horizontal; boxes are mapped back."""
        img = img.convert("RGB")
        work = img.transpose(Image.Transpose.ROTATE_270) if rotate_cw else img
        scale = max(1.0, TARGET_WIDTH / max(work.width, 1))
        scale = min(scale, 3.0)
        up = work.resize((round(work.width * scale), round(work.height * scale)), Image.Resampling.LANCZOS) if scale > 1 else work

        items = []
        for line in self._run(up).text_lines:
            x0, y0, x1, y1 = [v / scale for v in line.bbox]
            if rotate_cw:
                # (x, y) in the rotated image -> original: x_o = y, y_o = H_orig - x
                H = img.height
                x0, y0, x1, y1 = y0, H - x1, y1, H - x0
            text = line.text.strip()
            if text:
                items.append(TextItem(text=text, box=[x0, y0, x1, y1], conf=float(line.confidence or 1.0)))
        return items
