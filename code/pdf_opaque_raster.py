"""Make raster layers in Matplotlib PDFs fully opaque while preserving vectors."""
from __future__ import annotations

import os
from pathlib import Path

import fitz
import numpy as np


def make_raster_layers_opaque(path: Path) -> None:
    """Composite raster-layer soft masks onto white and remove PDF transparency.

    Matplotlib's PDF backend uses a soft mask when rasterized artists are
    embedded in an otherwise vector PDF.  The marker colors themselves are
    opaque, but the mask still requires PDF transparency compositing.  For the
    publication figures we instead precompose each raster layer onto white,
    leaving vector text and reference geometry untouched.
    """
    path = Path(path)
    doc = fitz.open(path)
    seen: set[int] = set()
    changed = False

    for page in doc:
        for image in page.get_images(full=True):
            xref, smask = int(image[0]), int(image[1])
            if xref in seen or smask <= 0:
                continue
            seen.add(xref)

            base = fitz.Pixmap(doc, xref)
            if base.colorspace is None:
                raise RuntimeError(f"raster layer {xref} has no colorspace")
            if base.n != 3:
                base = fitz.Pixmap(fitz.csRGB, base)

            mask = fitz.Pixmap(doc, smask)
            if mask.width != base.width or mask.height != base.height:
                raise RuntimeError(f"raster layer {xref} mask dimensions do not match")

            rgb = np.frombuffer(base.samples, dtype=np.uint8).reshape(
                base.height, base.width, 3
            )
            alpha = np.frombuffer(mask.samples, dtype=np.uint8).reshape(
                mask.height, mask.width, mask.n
            )[..., 0:1].astype(np.uint16)

            # Integer alpha compositing onto white, rounded to nearest byte.
            opaque = (
                (
                    rgb.astype(np.uint16) * alpha
                    + 255 * (255 - alpha)
                    + 127
                )
                // 255
            ).astype(np.uint8)

            for key in (
                "SMask", "Mask", "Decode", "DecodeParms", "Intent", "Interpolate"
            ):
                doc.xref_set_key(xref, key, "null")
            doc.xref_set_key(xref, "ColorSpace", "/DeviceRGB")
            doc.xref_set_key(xref, "BitsPerComponent", "8")
            doc.xref_set_key(xref, "Width", str(base.width))
            doc.xref_set_key(xref, "Height", str(base.height))
            doc.xref_set_key(xref, "Filter", "null")
            doc.update_stream(xref, opaque.tobytes(order="C"), compress=True)
            changed = True

    if not changed:
        doc.close()
        return

    tmp = path.with_name(path.name + ".opaque.tmp")
    try:
        # no_new_id makes this deterministic for byte-for-byte artifact checks.
        doc.save(
            tmp,
            garbage=4,
            deflate=True,
            clean=False,
            no_new_id=True,
        )
    finally:
        doc.close()
    os.replace(tmp, path)
