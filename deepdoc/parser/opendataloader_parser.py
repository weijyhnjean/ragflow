from __future__ import annotations

import html
import json
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Optional

import pdfplumber
import requests
from PIL import Image

from common.constants import MAXIMUM_PAGE_NUMBER

try:
    from deepdoc.parser.pdf_parser import NO_PAD_DOWN_MARKER, NO_PAD_UP_MARKER, RAGFlowPdfParser
except Exception:

    class RAGFlowPdfParser:
        pass

    NO_PAD_UP_MARKER = "\x00NOPADUP\x00"
    NO_PAD_DOWN_MARKER = "\x00NOPADDOWN\x00"


from deepdoc.parser.utils import extract_pdf_outlines


class OpenDataLoaderContentType(str, Enum):
    IMAGE = "image"
    TABLE = "table"
    TEXT = "text"
    EQUATION = "equation"


@dataclass
class _BBox:
    page_no: int
    x0: float
    y0: float
    x1: float
    y1: float


_TEXT_TYPES = {"heading", "title", "paragraph", "text", "list", "list_item", "caption"}
_TABLE_TYPES = {"table"}
_IMAGE_TYPES = {"image", "picture", "figure"}

# Pages are rendered at 72 dpi for coordinates; figure/table crops are cut from
# a re-render at this zoom so diagrams stay legible (72 dpi left a full
# architecture diagram at ~425x190 px).
_FIGURE_ZOOM = int(os.environ.get("OPENDATALOADER_FIGURE_ZOOM", "3") or "3")
# Picture elements smaller than this (in PDF points) on either side are logos
# and header/footer icons, not figures; they are dropped.
_MIN_FIGURE_PT = float(os.environ.get("OPENDATALOADER_MIN_FIGURE_PT", "60") or "60")
_FORMULA_TYPES = {"formula", "equation"}

# crop()'s citation-preview thumbnail pads a chunk's own bbox by a fixed
# amount on both sides "for context" (see crop() below). That's fine for a
# plain text citation, but naive_merge() groups sections up to
# chunk_token_num regardless of content type - so a chunk built around a
# "Figure N:"/"Table N:" caption line very often also swallows several
# unrelated following (or preceding) body paragraphs as their own real,
# tagged positions, not just padding. The actual figure/table content
# (very often a diagram drawn with native PDF vector graphics, which
# OpenDataLoader/Docling never reports as an `image`/`picture`/`figure`
# -typed element with its own bbox) sits adjacent to the caption's OWN
# position on the conventional side - above for figures, below for tables
# - so crop() needs to locate the caption's specific position within the
# merged chunk and crop around THAT, discarding the unrelated positions on
# the far side, rather than blindly unioning everything the merge grouped
# together (see reports/ragflow-local-patch-caption-crop-bias.md).
_FIGURE_CAPTION_RE = re.compile(r"^(figure|fig\.?|圖)\s*\d+\s*[:.：、]", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^(table|表)\s*\d+\s*[:.：、]", re.IGNORECASE)
_CAPTION_TAG_RE = re.compile(r"@@[0-9-]+\t[0-9.\t]+##")
_CAPTION_PAD_NEAR = int(os.environ.get("RAGFLOW_ODL_CAPTION_CROP_PAD_NEAR", "15"))
_CAPTION_PAD_FAR = int(os.environ.get("RAGFLOW_ODL_CAPTION_CROP_PAD_FAR", "260"))
_CAPTION_CROP_MARGIN = int(os.environ.get("RAGFLOW_ODL_CAPTION_CROP_MARGIN", "40"))
# Was 120 - that's ~1.6in of "extra context" padded onto EVERY plain text
# chunk's citation thumbnail on both sides, unconditionally, including
# chunks that happen to sit right next to a figure/table (nothing here
# knows that - crop() only ever sees one chunk's own text). At 120pt a
# short adjacent chunk's thumbnail routinely bled a recognizable fragment
# of the neighboring figure back into itself. Shrunk to keep genuine
# "a little surrounding context for a clicked text citation" value
# without the routine bleed-through.
_DEFAULT_CROP_PAD = int(os.environ.get("RAGFLOW_ODL_DEFAULT_CROP_PAD", "30"))


def _locate_caption_position_index(text: str) -> tuple[Optional[int], Optional[str]]:
    """Find which position tag (0-based, same order as extract_positions())
    in `text` belongs to a section whose own text is a bare Figure/Table
    caption line. Each `@@...##` tag is preceded by the text of every
    section merged into the chunk up to that point (see _walk_json's
    `text + tag`); when several sections share a segment (e.g. a caption
    immediately followed by the next heading, both merged before the next
    tagged section), the caption isn't necessarily the segment's last
    line - scan every line, nearest-to-the-tag first.

    Scans tags LAST-to-FIRST and returns the LAST caption-like section
    found (not the first): recurring page furniture - running headers,
    a document's own "Alphabetical Index of Terms" style boilerplate -
    can itself look like a "Table N:"/"Figure N:" caption and reliably
    appears as LEADING content merged ahead of a chunk's own real
    subject, never trailing after it. Preferring the last match is far
    more robust against that than the first.

    Returns (index, "figure"|"table") for the caption-like section
    closest to the end of `text`, or (None, None).
    """
    parts = _CAPTION_TAG_RE.split(text)
    tags = _CAPTION_TAG_RE.findall(text)
    for idx in reversed(range(len(tags))):
        seg_text = parts[idx] if idx < len(parts) else ""
        lines = [ln.strip() for ln in seg_text.strip().splitlines() if ln.strip()]
        for candidate in reversed(lines):
            if _FIGURE_CAPTION_RE.match(candidate):
                return idx, "figure"
            if _TABLE_CAPTION_RE.match(candidate):
                return idx, "table"
    return None, None


def _as_float(v) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def _bbox_from_element(el: dict) -> Optional[_BBox]:
    bb = el.get("bounding box") or el.get("bounding_box") or el.get("bbox")
    pn = el.get("page number")
    if pn is None:
        pn = el.get("page_number")
    if pn is None:
        pn = el.get("page")
    if bb is None or pn is None:
        return None
    if not isinstance(bb, (list, tuple)) or len(bb) < 4:
        return None
    coords = [_as_float(x) for x in bb[:4]]
    if any(c is None for c in coords):
        return None
    try:
        page_no = int(pn)
    except Exception:
        return None
    # OpenDataLoader emits [left, bottom, right, top] in PDF points.
    left, bottom, right, top = coords
    x0, x1 = min(left, right), max(left, right)
    y0, y1 = min(bottom, top), max(bottom, top)
    return _BBox(page_no=page_no, x0=x0, y0=y0, x1=x1, y1=y1)


def _element_text(el: dict) -> str:
    content = el.get("content")
    if isinstance(content, str):
        return content
    text = el.get("text")
    if isinstance(text, str):
        return text
    # tables may expose cells; join row-wise if needed
    cells = el.get("cells")
    if isinstance(cells, list):
        rows: dict[int, list[str]] = {}
        for c in cells:
            if not isinstance(c, dict):
                continue
            raw_row = c.get("row")
            if raw_row is None:
                raw_row = c.get("row_index")
            try:
                # a non-numeric row label must not abort the whole parse; also treat
                # row 0 as a real index rather than "missing" (the `or` chain did not).
                row_idx = int(raw_row) if raw_row is not None else 0
            except (TypeError, ValueError):
                row_idx = 0
            rows.setdefault(row_idx, []).append(str(c.get("content") or c.get("text") or ""))
        return "\n".join(" | ".join(v) for _, v in sorted(rows.items()))
    return ""


def _element_html(el: dict) -> str:
    for key in ("html", "html_content"):
        v = el.get(key)
        if isinstance(v, str) and v.strip():
            return v
    # Docling tables: rebuild HTML from table_cells
    cells = el.get("table_cells")
    if isinstance(cells, list) and cells:
        try:
            num_rows = int(el.get("num_rows") or 0)
            num_cols = int(el.get("num_cols") or 0)
        except (TypeError, ValueError):
            num_rows = num_cols = 0
        if num_rows > 0 and num_cols > 0:
            grid: list[list[dict]] = [[{} for _ in range(num_cols)] for _ in range(num_rows)]
            for c in cells:
                if not isinstance(c, dict):
                    continue
                try:
                    # cells come from the external opendataloader/Docling json, so a
                    # null/non-numeric offset or span must skip the cell, not crash the parse.
                    r = int(c.get("start_row_offset_idx") or 0)
                    col = int(c.get("start_col_offset_idx") or 0)
                    row_span = max(1, int(c.get("row_span") or 1))
                    col_span = max(1, int(c.get("col_span") or 1))
                except (TypeError, ValueError):
                    continue
                # a cell may carry a null or non-string text; coerce before escaping.
                text = html.escape(str(c.get("text") or ""))
                if 0 <= r < num_rows and 0 <= col < num_cols:
                    grid[r][col] = {"text": text, "row_span": row_span, "col_span": col_span}
                    # Mark spanned positions as occupied so they are skipped
                    for dr in range(row_span):
                        for dc in range(col_span):
                            if dr == 0 and dc == 0:
                                continue
                            rr, cc = r + dr, col + dc
                            if 0 <= rr < num_rows and 0 <= cc < num_cols:
                                grid[rr][cc] = {"_skip": True}
            rows_html = []
            for row in grid:
                cols = []
                for cell_data in row:
                    if cell_data.get("_skip"):
                        continue
                    if not cell_data:
                        continue
                    attrs = ""
                    if cell_data.get("row_span", 1) > 1:
                        attrs += f' rowspan="{cell_data["row_span"]}"'
                    if cell_data.get("col_span", 1) > 1:
                        attrs += f' colspan="{cell_data["col_span"]}"'
                    cols.append(f"<td{attrs}>{cell_data['text']}</td>")
                rows_html.append("<tr>" + "".join(cols) + "</tr>")
            return "<table>" + "".join(rows_html) + "</table>"
    return ""


def _table_cell_text(cell: dict) -> str:
    parts = []
    for kid in cell.get("kids", []) or []:
        if not isinstance(kid, dict):
            continue
        t = _element_text(kid).strip()
        if t:
            parts.append(t)
    return " ".join(parts)


def _table_html(el: dict) -> str:
    """Render a table element as an HTML <table>.

    Prefers _element_html (handles an explicit html/html_content key, and
    the Docling table_cells grid with row/col spans). Only for the legacy
    OpenDataLoader-native tree shape (type=="table" holding nested
    rows -> cells -> kids, no table_cells) do we walk rows/cells ourselves.
    """
    rendered = _element_html(el)
    if rendered:
        return rendered

    rows = el.get("rows")
    if not isinstance(rows, list) or not rows:
        return _element_text(el)

    html_rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        html_cells = []
        for cell in row.get("cells", []) or []:
            if not isinstance(cell, dict):
                continue
            attrs = ""
            rs = cell.get("row span", 1)
            cs = cell.get("column span", 1)
            if isinstance(rs, (int, float)) and rs > 1:
                attrs += f' rowspan="{int(rs)}"'
            if isinstance(cs, (int, float)) and cs > 1:
                attrs += f' colspan="{int(cs)}"'
            html_cells.append(f"<td{attrs}>{html.escape(_table_cell_text(cell))}</td>")
        html_rows.append("<tr>" + "".join(html_cells) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>"


# ---------------------------------------------------------------------------
# DoclingDocument → intermediate format adapter
# ---------------------------------------------------------------------------
# The opendataloader-pdf-hybrid service (/v1/convert/file) returns a
# DoclingDocument JSON whose structure differs from the original OpenDataLoader
# format.  This adapter normalises it so _transfer_from_json can consume it.
# ---------------------------------------------------------------------------

_DOCLING_TEXT_LABELS = {
    "paragraph",
    "text",
    "section_header",
    "title",
    "heading",
    "list_item",
    "code",
    "caption",
    "footnote",
    "page_header",
    "page_footer",
}
_DOCLING_TABLE_LABELS = {"table"}
_DOCLING_PICTURE_LABELS = {"picture", "figure"}
_DOCLING_FORMULA_LABELS = {"formula"}


def _normalize_docling_response(doc: dict, page_heights: dict[int, float] | None = None) -> list[dict]:
    """Convert a DoclingDocument JSON into the intermediate element format
    that _iter_elements / _transfer_from_json / _bbox_from_element expect.

    Each returned element dict has:
      - "type": element type string (table, picture, paragraph, section_header, …)
      - "text": or "content" for text content
      - "page_number": page number
      - "bounding_box": [left, bottom, right, top] flat array in PDF points
      - "html": rebuilt HTML for tables (optional)
      - "cells": / "table_cells": for tables (optional)

    Parameters:
      doc: the DoclingDocument JSON dict.
      page_heights: optional mapping from page_no (1-based) to page height
                    in PDF points.  When provided, Y coordinates from
                    Docling's TOPLEFT origin are flipped to bottom-left
                    origin.  When absent the raw values are used (may
                    produce incorrect positions).
    """
    if page_heights is None:
        page_heights = {}
    elements: list[dict] = []

    # --- texts ---
    for item in doc.get("texts") or []:
        if not isinstance(item, dict):
            continue
        lbl = (item.get("label") or "").lower()
        if lbl in {"page_header", "page_footer"}:
            continue
        el_type = lbl  # preserve original label (section_header, paragraph, etc.)
        text = item.get("text", "")
        page_no, bbox_arr = _extract_docling_prov(item, page_heights)
        el: dict[str, Any] = {"type": el_type, "text": text}
        if page_no is not None:
            el["page_number"] = page_no
        if bbox_arr is not None:
            el["bounding_box"] = bbox_arr
        elements.append(el)

    # --- tables ---
    for item in doc.get("tables") or []:
        if not isinstance(item, dict):
            continue
        el_type = "table"
        page_no, bbox_arr = _extract_docling_prov(item, page_heights)
        # DoclingDocument nests the grid under item["data"]; reading only the
        # top level left every table with no cells, so its text was lost.
        data = item.get("data") if isinstance(item.get("data"), dict) else {}
        el: dict[str, Any] = {
            "type": el_type,
            "table_cells": item.get("table_cells") or data.get("table_cells") or [],
            "num_rows": item.get("num_rows") or data.get("num_rows") or 0,
            "num_cols": item.get("num_cols") or data.get("num_cols") or 0,
        }
        if page_no is not None:
            el["page_number"] = page_no
        if bbox_arr is not None:
            el["bounding_box"] = bbox_arr
        elements.append(el)

    # --- pictures ---
    for item in doc.get("pictures") or []:
        if not isinstance(item, dict):
            continue
        el_type = "picture"
        # Try to get caption from embedded data or referenced captions
        caption = ""
        # Some picture items may have a "data" field with description
        data = item.get("data")
        if isinstance(data, dict):
            caption = data.get("description", "")
        page_no, bbox_arr = _extract_docling_prov(item, page_heights)
        el: dict[str, Any] = {"type": el_type, "content": caption}
        if page_no is not None:
            el["page_number"] = page_no
        if bbox_arr is not None:
            el["bounding_box"] = bbox_arr
        elements.append(el)

    return elements


def _extract_docling_prov(item: dict, page_heights: dict[int, float] | None = None) -> tuple[Optional[int], Optional[list[float]]]:
    """Extract page number and bounding box from a Docling item's prov list.

    Docling prov format: [{"page_no": int, "bbox": {"l": float, "t": float,
    "r": float, "b": float, "coord_origin": "TOPLEFT"}}]

    Returns (page_no, [left, bottom, right, top]) in PDF points with
    bottom-left origin (matching OpenDataLoader convention).

    When a page_heights mapping is provided, Docling's TOPLEFT Y coordinates
    are flipped using the page height.  Without it the raw values are
    returned as-is (which places the bounding box at the wrong vertical
    position).
    """
    if page_heights is None:
        page_heights = {}
    prov_list = item.get("prov")
    if not isinstance(prov_list, list) or not prov_list:
        return None, None
    # Use the first provenance entry
    prov = prov_list[0]
    page_no = prov.get("page_no")
    if page_no is None:
        return None, None
    bbox = prov.get("bbox")
    if not isinstance(bbox, dict):
        return None, None
    left = _as_float(bbox.get("l"))
    top_from_top = _as_float(bbox.get("t"))
    right = _as_float(bbox.get("r"))
    bottom_from_top = _as_float(bbox.get("b"))
    if any(v is None for v in (left, top_from_top, right, bottom_from_top)):
        return None, None
    # Docling reports each bbox's origin. docling-fast emits BOTTOMLEFT for
    # texts, tables and pictures alike; flipping those as if they were TOPLEFT
    # mirrored every element vertically (a figure in the top half of a page was
    # cropped from the bottom half). Only TOPLEFT boxes need the flip.
    origin = str(bbox.get("coord_origin") or "TOPLEFT").upper()
    if origin == "BOTTOMLEFT":
        return int(page_no), [left, min(top_from_top, bottom_from_top), right, max(top_from_top, bottom_from_top)]
    # TOPLEFT: t = distance from the top of the page. Convert to bottom-left
    # origin using the page height when available.
    page_height = page_heights.get(int(page_no))
    if page_height is not None:
        bottom_to_bottom = page_height - bottom_from_top
        top_to_bottom = page_height - top_from_top
    else:
        # Fallback: raw values (incorrect positions but better than nothing)
        bottom_to_bottom = bottom_from_top
        top_to_bottom = top_from_top
    return int(page_no), [left, bottom_to_bottom, right, top_to_bottom]


class OpenDataLoaderParser(RAGFlowPdfParser):
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.page_images: list[Image.Image] = []
        self._pdf_bytes: bytes | None = None
        self._page_zoomin = 1
        self._hires_cache: dict[int, Image.Image] = {}
        self.page_from = 0
        self.page_to = 10_000
        self.outlines = []
        self.api_url = os.environ.get("OPENDATALOADER_APISERVER", "").rstrip("/")
        self.api_key = os.environ.get("OPENDATALOADER_API_KEY", "").strip()
        try:
            self.timeout = int(os.environ.get("OPENDATALOADER_TIMEOUT", "600") or "600")
        except ValueError:
            self.logger.warning("[OpenDataLoader] Invalid OPENDATALOADER_TIMEOUT, falling back to 600s")
            self.timeout = 600

    def check_installation(self) -> bool:
        """Return True when the OpenDataLoader service is reachable."""
        if not self.api_url:
            self.logger.warning("[OpenDataLoader] OPENDATALOADER_APISERVER is not set. Start the opendataloader service and set the env var.")
            return False
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            resp = requests.get(f"{self.api_url}/health", timeout=5, headers=headers)
            if resp.status_code == 200:
                return True
            self.logger.warning(f"[OpenDataLoader] Health check returned {resp.status_code}: {resp.text[:200]}")
            return False
        except Exception as exc:
            self.logger.warning(f"[OpenDataLoader] Health check failed: {exc}")
            return False

    def __images__(self, fnm, zoomin: int = 1, page_from=0, page_to=MAXIMUM_PAGE_NUMBER, callback=None):
        self.page_from = page_from
        self.page_to = page_to
        bytes_io = None
        try:
            if not isinstance(fnm, (str, PathLike)):
                bytes_io = fnm if isinstance(fnm, BytesIO) else BytesIO(fnm)
            opener = pdfplumber.open(fnm) if isinstance(fnm, (str, PathLike)) else pdfplumber.open(bytes_io)
            with opener as pdf:
                pages = pdf.pages[page_from:page_to]
                self.page_images = [p.to_image(resolution=72 * zoomin, antialias=True).original for p in pages]
            if bytes_io is not None:
                self._pdf_bytes = bytes_io.getvalue()
            else:
                with open(fnm, "rb") as f:
                    self._pdf_bytes = f.read()
            self._page_zoomin = zoomin
            self._hires_cache = {}
        except Exception as e:
            self.page_images = []
            self.logger.exception(e)
        finally:
            if bytes_io:
                bytes_io.close()

    def _make_line_tag(self, bbox: _BBox) -> str:
        if bbox is None:
            return ""
        # Guard: only emit a crop tag when the page was actually rendered.
        if not self.page_images or bbox.page_no <= 0 or len(self.page_images) < bbox.page_no:
            return ""
        x0, x1 = bbox.x0, bbox.x1
        # OpenDataLoader bbox uses PDF coordinate space (origin bottom-left).
        # Convert to image-space (origin top-left) by subtracting from page height.
        _, page_height = self.page_images[bbox.page_no - 1].size
        top = page_height - bbox.y1
        bott = page_height - bbox.y0
        return "@@{}\t{:.1f}\t{:.1f}\t{:.1f}\t{:.1f}##".format(bbox.page_no, x0, x1, top, bott)

    @staticmethod
    def extract_positions(txt: str) -> list[tuple[list[int], float, float, float, float]]:
        poss = []
        for tag in re.findall(r"@@[0-9-]+\t[0-9.\t]+##", txt):
            pn, left, right, top, bottom = tag.strip("#").strip("@").split("\t")
            left, right, top, bottom = float(left), float(right), float(top), float(bottom)
            poss.append(([int(p) - 1 for p in pn.split("-")], left, right, top, bottom))
        return poss

    def crop(self, text: str, ZM: int = 1, need_position: bool = False):
        if not self.page_images:
            return (None, None) if need_position else None
        imgs = []
        raw_poss = self.extract_positions(text)
        if not raw_poss:
            return (None, None) if need_position else None
        # Drop positions whose page indices fall outside the rendered range.
        max_page = len(self.page_images) - 1
        keep_flags = [all(0 <= pn <= max_page for pn in p[0]) for p in raw_poss]
        poss = [p for p, k in zip(raw_poss, keep_flags) if k]
        if not poss:
            return (None, None) if need_position else None
        GAP = 6
        cap_idx, caption_bias = _locate_caption_position_index(text)
        if cap_idx is not None and cap_idx < len(keep_flags) and keep_flags[cap_idx]:
            # Translate the caption's index in the unfiltered tag order
            # into its index in the (possibly shorter) filtered `poss`.
            cap_idx = sum(keep_flags[:cap_idx])
        else:
            cap_idx, caption_bias = None, None
        if cap_idx is not None:
            if caption_bias == "figure":
                # Figures conventionally sit ABOVE their caption - drop
                # whatever unrelated positions the merge grouped in below it.
                poss = poss[: cap_idx + 1]
            elif caption_bias == "table":
                # Tables conventionally sit BELOW their caption - drop
                # whatever unrelated positions the merge grouped in above it.
                poss = poss[cap_idx:]
        pad_up, pad_down = _DEFAULT_CROP_PAD, _DEFAULT_CROP_PAD
        # A chunk that _split_chunk_at_caption (rag/app/naive.py) split off
        # right after a figure's caption (or right before a table's) still
        # isn't itself caption_bias - it's the UNRELATED neighbor - but
        # padding it by the generic default on the side facing the
        # figure/table it was split away from can still bleed a fragment
        # of that figure/table back into THIS chunk's own thumbnail.
        if NO_PAD_UP_MARKER in text:
            pad_up = _CAPTION_PAD_NEAR
        if NO_PAD_DOWN_MARKER in text:
            pad_down = _CAPTION_PAD_NEAR
        ctx_left, ctx_right = None, None
        if caption_bias == "figure":
            pad_up, pad_down = _CAPTION_PAD_FAR, _CAPTION_PAD_NEAR
        elif caption_bias == "table":
            pad_up, pad_down = _CAPTION_PAD_NEAR, _CAPTION_PAD_FAR
        if caption_bias:
            # A caption's own bbox is usually narrower than the figure/
            # table it describes (centered short text vs. a full-width
            # diagram) - widen the crop horizontally too, not just the
            # padded side, so we don't clip the diagram's edges.
            page_w = self.page_images[poss[0][0][0]].size[0]
            ctx_left = float(_CAPTION_CROP_MARGIN)
            ctx_right = float(max(ctx_left + 1, page_w - _CAPTION_CROP_MARGIN))
        pos = poss[0]
        top_left = ctx_left if ctx_left is not None else pos[1]
        top_right = ctx_right if ctx_right is not None else pos[2]
        poss.insert(0, ([pos[0][0]], top_left, top_right, max(0, pos[3] - pad_up), max(pos[3] - GAP, 0)))
        pos = poss[-1]
        bot_left = ctx_left if ctx_left is not None else pos[1]
        bot_right = ctx_right if ctx_right is not None else pos[2]
        poss.append(([pos[0][-1]], bot_left, bot_right, min(self.page_images[pos[0][-1]].size[1], pos[4] + GAP), min(self.page_images[pos[0][-1]].size[1], pos[4] + pad_down)))
        positions = []
        for ii, (pns, left, right, top, bottom) in enumerate(poss):
            if bottom <= top:
                bottom = top + 4
            img0 = self.page_images[pns[0]]
            x0, y0, x1, y1 = int(left), int(top), int(right), int(min(bottom, img0.size[1]))
            crop0 = img0.crop((x0, y0, x1, y1))
            imgs.append(crop0)
            if 0 < ii < len(poss) - 1:
                positions.append((pns[0] + self.page_from, x0, x1, y0, y1))
            remain_bottom = bottom - img0.size[1]
            for pn in pns[1:]:
                if remain_bottom <= 0:
                    break
                page = self.page_images[pn]
                x0, y0, x1, y1 = int(left), 0, int(right), int(min(remain_bottom, page.size[1]))
                cimgp = page.crop((x0, y0, x1, y1))
                imgs.append(cimgp)
                if 0 < ii < len(poss) - 1:
                    positions.append((pn + self.page_from, x0, x1, y0, y1))
                remain_bottom -= page.size[1]
        if not imgs:
            return (None, None) if need_position else None
        height = sum(i.size[1] + GAP for i in imgs)
        width = max(i.size[0] for i in imgs)
        pic = Image.new("RGB", (width, int(height)), (245, 245, 245))
        h = 0
        for ii, img in enumerate(imgs):
            if ii == 0 or ii + 1 == len(imgs):
                img = img.convert("RGBA")
                overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                overlay.putalpha(128)
                img = Image.alpha_composite(img, overlay).convert("RGB")
            pic.paste(img, (0, int(h)))
            h += img.size[1] + GAP
        return (pic, positions) if need_position else pic

    def _cropout_region(self, bbox: _BBox, zoomin: int = 1):
        if not self.page_images:
            return None, ""
        idx = (bbox.page_no - 1) - self.page_from
        if idx < 0 or idx >= len(self.page_images):
            return None, ""
        page_img = self.page_images[idx]
        W, H = page_img.size
        x0 = max(0.0, min(float(bbox.x0), W - 1))
        y0 = max(0.0, min(float(H - bbox.y1), H - 1))
        x1 = max(x0 + 1.0, min(float(bbox.x1), W))
        y1 = max(y0 + 1.0, min(float(H - bbox.y0), H))
        # Figure/table crops are what users and the vision LLM actually look
        # at, so cut them from a FIGURE_ZOOM render of the page rather than the
        # 72-dpi one used for coordinates; positions stay in page-image space.
        src_img, scale = self._hires_page(idx, page_img)
        try:
            crop = src_img.crop((int(x0 * scale), int(y0 * scale), int(x1 * scale), int(y1 * scale))).convert("RGB")
        except Exception:
            return None, ""
        pos = (bbox.page_no - 1 if bbox.page_no > 0 else 0, x0, x1, y0, y1)
        return crop, [pos]

    def _hires_page(self, idx: int, page_img: Image.Image) -> tuple[Image.Image, float]:
        zoom = max(_FIGURE_ZOOM, getattr(self, "_page_zoomin", 1))
        pdf_bytes = getattr(self, "_pdf_bytes", None)
        if zoom <= getattr(self, "_page_zoomin", 1) or not pdf_bytes:
            return page_img, 1.0
        cache = self._hires_cache
        if idx not in cache:
            try:
                with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                    hires = pdf.pages[self.page_from + idx].to_image(resolution=72 * zoom, antialias=True).original
            except Exception as e:
                self.logger.warning(f"[OpenDataLoader] high-res render of page {idx + 1} failed, using page image: {e}")
                return page_img, 1.0
            cache.clear()  # pictures arrive in page order; one page at a time bounds memory
            cache[idx] = hires
        hires = cache[idx]
        return hires, hires.size[0] / page_img.size[0]

    def _classify(self, el_type: str) -> str:
        t = (el_type or "").lower()
        if t in _TABLE_TYPES:
            return OpenDataLoaderContentType.TABLE.value
        if t in _IMAGE_TYPES:
            return OpenDataLoaderContentType.IMAGE.value
        if t in _FORMULA_TYPES:
            return OpenDataLoaderContentType.EQUATION.value
        # Preserve the original structural type (heading, title, paragraph,
        # list, caption, …) so downstream parsers can apply heading/title heuristics.
        return t if t else OpenDataLoaderContentType.TEXT.value

    def _transfer_from_json(self, root: Any, parse_method: str):
        sections: list[tuple[str, ...]] = []
        tables: list = []
        self._walk_json(root, sections, tables, parse_method)
        return sections, tables

    def _walk_json(self, node: Any, sections: list, tables: list, parse_method: str) -> None:
        """Recursively walk the OpenDataLoader/Docling JSON tree.

        Table and image elements are consumed whole - their own nested
        rows/cells/kids (legacy tree shape) or table_cells (Docling shape)
        are NOT walked further - so a table's content is emitted exactly
        once, as a single HTML table, instead of once per row (via the
        "cells" fallback in _element_text) AND again once per cell
        paragraph (via recursing into the row/cell's children). That
        double-count used to inflate a table-heavy document's section count
        by roughly rows+cells extra entries, with tables never actually
        classified as tables in the legacy tree shape (a bare "table row"/
        "table cell" node just fell through as generic text) - see
        samples/pdf/*FaultAndAlarm* for a document dense enough (144
        tables, 7000+ cells) for this to blow the chunking pipeline's
        memory budget.
        """
        if isinstance(node, list):
            for item in node:
                self._walk_json(item, sections, tables, parse_method)
            return
        if not isinstance(node, dict):
            return

        raw_type = (node.get("type") or "").lower()
        el_type = self._classify(raw_type)
        bbox = _bbox_from_element(node)

        if raw_type in _TABLE_TYPES:
            table_html = _table_html(node)
            img = None
            positions = ""
            if bbox:
                img, positions = self._cropout_region(bbox)
            tables.append(((img, table_html), positions if positions else ""))
            return  # table content fully captured above - do not descend

        if raw_type in _IMAGE_TYPES:
            img = None
            positions = ""
            if bbox and min(abs(bbox.x1 - bbox.x0), abs(bbox.y1 - bbox.y0)) < _MIN_FIGURE_PT:
                return  # logos and header/footer icons, not figures
            if bbox:
                img, positions = self._cropout_region(bbox)
            caption = _element_text(node)
            tables.append(((img, [caption] if caption else [""]), positions if positions else ""))
            return  # images are leaves - nothing further to walk

        if "content" in node or "text" in node or "cells" in node or "table_cells" in node:
            tag = self._make_line_tag(bbox) if bbox else ""
            text = _element_text(node).strip()
            if text:
                if parse_method in {"manual", "pipeline"}:
                    sections.append((text, el_type, tag))
                elif parse_method == "paper":
                    sections.append((text + tag, el_type))
                else:
                    sections.append((text, tag))

        for v in node.values():
            self._walk_json(v, sections, tables, parse_method)

    @staticmethod
    def _sections_from_markdown(md: str, parse_method: str) -> list[tuple[str, ...]]:
        txt = (md or "").strip()
        if not txt:
            return []
        if parse_method in {"manual", "pipeline"}:
            return [(txt, OpenDataLoaderContentType.TEXT.value, "")]
        if parse_method == "paper":
            return [(txt, OpenDataLoaderContentType.TEXT.value)]
        return [(txt, "")]

    def parse_pdf(
        self,
        filepath: str | PathLike[str],
        binary: BytesIO | bytes | None = None,
        callback: Optional[Callable] = None,
        *,
        parse_method: str = "raw",
        hybrid: Optional[str] = None,
        image_output: Optional[str] = None,
        sanitize: Optional[bool] = None,
        from_page: int = 0,
        to_page: int = MAXIMUM_PAGE_NUMBER,
    ):
        self.outlines = extract_pdf_outlines(binary if binary is not None else filepath)

        if not self.api_url:
            raise RuntimeError("[OpenDataLoader] OPENDATALOADER_APISERVER is not configured. Please start the opendataloader service and set the env var.")

        # Render page images locally — used by _make_line_tag() and crop().
        # The image rendering stays on the RAGFlow host; only the Java conversion
        # runs inside the opendataloader service container.
        #
        # Deliberately NOT restricted to [from_page, to_page) even though this
        # call may be for one page-range subtask of a larger split: elements
        # returned by the /v1/convert/file page_ranges-restricted request below
        # keep the PDF's true (absolute) page numbers (verified against the
        # live service), and _make_line_tag()/crop() index self.page_images by
        # that absolute bbox.page_no. Restricting the local render here would
        # desync the two and crop the wrong page.
        try:
            if binary is not None:
                src = BytesIO(binary) if isinstance(binary, (bytes, bytearray)) else binary
                self.__images__(src, zoomin=1)
            else:
                self.__images__(str(filepath), zoomin=1)
        except Exception as e:
            self.logger.warning(f"[OpenDataLoader] render pages failed: {e}")

        # Build page-height lookup for Docling TOPLEFT → bottom-left
        # coordinate conversion.  Pages are 1-based in Docling.
        page_heights: dict[int, float] = {}
        for i, img in enumerate(self.page_images):
            if img is not None:
                page_heights[i + 1] = float(img.size[1])

        # Read PDF bytes for the multipart upload
        if binary is not None:
            pdf_bytes = binary if isinstance(binary, (bytes, bytearray)) else binary.getvalue()
        else:
            with open(filepath, "rb") as fh:
                pdf_bytes = fh.read()

        filename = Path(str(filepath)).name or "input.pdf"

        if callback:
            callback(0.1, f"[OpenDataLoader] Sending '{filename}' to service")

        # Docling Fast Server endpoint: POST /v1/convert/file
        # - files: PDF file (multipart/form-data)
        # - page_ranges: optional, e.g. "1-5"
        form_data: dict[str, str] = {"to_formats": '["json", "md"]'}
        # RAGFlow splits large documents into multiple page-range tasks
        # (from_page/to_page, 0-indexed, to_page exclusive). Without this,
        # every task re-sent and re-OCR'd the WHOLE document instead of just
        # its own slice - harmless for final chunk correctness (elements
        # outside the slice are simply never referenced by this task) but
        # wasteful (up to N* the remote OCR/table-analysis work for an
        # N-way split). Only restrict when the caller actually asked for a
        # sub-range; the common single-task case (from_page=0,
        # to_page=MAXIMUM_PAGE_NUMBER) still converts the whole document.
        if from_page > 0 or to_page < MAXIMUM_PAGE_NUMBER:
            form_data["page_ranges"] = f"{from_page + 1}-{to_page}"
        if hybrid:
            form_data["hybrid"] = hybrid
        if image_output:
            form_data["image_output"] = image_output
        if sanitize is not None:
            form_data["sanitize"] = "true" if sanitize else "false"

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                self.logger.info(f"[OpenDataLoader] POST {self.api_url}/v1/convert/file for '{filename}' (attempt {attempt})")
                resp = requests.post(
                    url=f"{self.api_url}/v1/convert/file",
                    files={"files": (filename, pdf_bytes, "application/pdf")},
                    data=form_data,
                    headers=headers,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                result = resp.json()
                break
            except Exception as exc:
                last_exc = exc
                self.logger.warning(f"[OpenDataLoader] attempt {attempt} failed: {exc}")
        else:
            raise RuntimeError(f"[OpenDataLoader] service call failed after 3 attempts: {last_exc}") from last_exc

        if callback:
            callback(0.7, "[OpenDataLoader] Processing response")

        # /v1/convert/file response structure (nested):
        #   {"status": ..., "document": {"json_content": {DoclingDocument}}, "processing_time": ...}
        json_doc = None
        md_text = None
        if isinstance(result, dict):
            doc = result.get("document")
            inner = None
            if isinstance(doc, dict):
                inner = doc.get("json_content")
                if isinstance(inner, str):
                    try:
                        inner = json.loads(inner)
                    except (json.JSONDecodeError, TypeError):
                        self.logger.warning("[OpenDataLoader] json_content is a string but not valid JSON")
                        inner = None

            # Use DoclingDocument if found at inner, otherwise fall back
            if isinstance(inner, dict) and ("texts" in inner or "tables" in inner or "pictures" in inner):
                json_doc = _normalize_docling_response(inner, page_heights)
            elif isinstance(doc, dict) and ("texts" in doc or "tables" in doc or "pictures" in doc):
                json_doc = _normalize_docling_response(doc, page_heights)
            elif isinstance(result, dict) and ("texts" in result or "tables" in result or "pictures" in result):
                json_doc = _normalize_docling_response(result, page_heights)
            else:
                # Legacy / flat format
                json_doc = result.get("json_doc")
                md_text = result.get("md_text")
        elif isinstance(result, str):
            md_text = result

        sections: list[tuple[str, ...]] = []
        tables: list = []
        if json_doc is not None:
            sections, tables = self._transfer_from_json(json_doc, parse_method=parse_method)
            self.logger.info(f"[OpenDataLoader] Extracted {len(sections)} sections, {len(tables)} tables")
        if not sections and md_text:
            sections = self._sections_from_markdown(md_text, parse_method=parse_method)

        if callback:
            callback(1.0, f"[OpenDataLoader] Done. Sections: {len(sections)}, Tables: {len(tables)}")

        return sections, tables


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = OpenDataLoaderParser()
    print("OpenDataLoader service reachable:", parser.check_installation())
