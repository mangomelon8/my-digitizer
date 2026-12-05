"""
NE111 Term Project - Plot Digitizer
===================================
A single-page Streamlit web app for extracting x-y data from an image of a graph.

Workflow
--------
1. Upload an image (png / jpg / gif / tiff, colour or greyscale).
2. Calibrate: click the origin, the end of the x-axis and the end of the y-axis,
   and enter the real values of those points in the Axes section.
   The calibration is an affine mapping, so a scan that is somewhat rotated is
   handled correctly. Linear, semi-log and log-log axes are supported.
3. Digitize: click the data points. Each dataset gets its own colour.
4. Download the CSV. After downloading you can load a new image.

Run locally:   streamlit run app.py
"""

import csv
import html
import io
import math
import re

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", layout="wide")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
HIGHLIGHT = "#F2D24B"          # highlighter yellow: the app's single accent
GRAPHITE = "#1C1F22"
CAL_COLOR = "#E11DCB"          # calibration markers (magenta stands out on most plots)
PALETTE = [                     # one colour per dataset, chosen to be distinct on white
    "#E6194B", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD",
    "#00A6A6", "#D62AA0", "#8C564B", "#7F7F00", "#17195E",
]
CAL_KEYS = ["origin", "xaxis", "yaxis"]
MODES = ["origin", "xaxis", "yaxis", "data"]
MODE_LABELS = {"origin": "Origin", "xaxis": "X-axis end", "yaxis": "Y-axis end", "data": "Data points"}
RENDER_WIDTH = 1000             # resolution the image is drawn at; it is scaled to fit the column

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@500;600;700&display=swap');

/* Leave room for Streamlit Cloud's top bar so it never covers the title */
.block-container {{ padding-top: 4.25rem; padding-bottom: 3rem; max-width: 1480px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.stAppDeployButton {{ display: none; }}

/* Header */
.pd-title {{ font-family: 'Barlow Semi Condensed', 'Barlow', sans-serif; font-weight: 700;
             font-size: 1.9rem; line-height: 1.25; color: #F4F2ED; margin: 0;
             padding-top: 0.1em; }}
.pd-subtitle {{ color: #9A9FA5; font-size: 1rem; margin-top: 0.25rem; }}
.pd-file {{ color: #9A9FA5; font-size: 0.95rem; text-align: right; overflow: hidden;
            text-overflow: ellipsis; white-space: nowrap; }}
.pd-file b {{ color: #E9E7E2; font-weight: 500; }}

/* The instruction: the one loud element on the page */
.pd-instruction-wrap {{ margin: 0.4rem 0 0.2rem; }}
.pd-instruction {{ font-family: 'Barlow Semi Condensed', 'Barlow', sans-serif; font-weight: 600;
                   font-size: 2.15rem; line-height: 1.25; color: {GRAPHITE};
                   background: linear-gradient({HIGHLIGHT}, {HIGHLIGHT}) no-repeat;
                   background-size: 100% 100%; padding: 0.02em 0.3em 0.06em;
                   border-radius: 2px 6px 3px 7px;
                   -webkit-box-decoration-break: clone; box-decoration-break: clone;
                   animation: pd-swipe 0.45s cubic-bezier(.2,.7,.3,1); }}
@keyframes pd-swipe {{ from {{ background-size: 0% 100%; color: #F4F2ED; }}
                       to {{ background-size: 100% 100%; color: {GRAPHITE}; }} }}
@media (prefers-reduced-motion: reduce) {{ .pd-instruction {{ animation: none; }} }}
.pd-help {{ color: #B9BDC2; font-size: 1.05rem; line-height: 1.5; margin: 0.7rem 0 1rem;
            max-width: 62ch; }}
.pd-help b {{ color: #F4F2ED; font-weight: 600; }}
.pd-warn {{ color: {HIGHLIGHT}; }}
.pd-dot {{ display: inline-block; width: 0.7em; height: 0.7em; border-radius: 50%;
           margin: 0 0.3em -0.05em 0.1em; box-shadow: 0 0 0 1px rgba(255,255,255,0.35); }}

/* Right-hand column: one column of controls split by rules, not a stack of cards */
.pd-h {{ font-family: 'Barlow Semi Condensed', 'Barlow', sans-serif; font-weight: 600;
         font-size: 1.3rem; color: #F4F2ED; margin: 0 0 0.1rem; }}
.pd-note {{ color: #9A9FA5; font-size: 0.92rem; line-height: 1.45; margin-bottom: 0.4rem; }}
.pd-rule {{ border: 0; border-top: 1px solid #353A40; margin: 0.5rem 0 0.4rem; }}

/* Primary buttons carry dark text on the yellow */
button[kind="primary"], button[kind="primary"] p,
button[data-testid^="stBaseButton-primary"], button[data-testid^="stBaseButton-primary"] p {{
    color: {GRAPHITE} !important; font-weight: 600; }}

/* Keep the graph in view while the controls on the right scroll */
[data-testid='stLayoutWrapper']:has(> .st-key-plot_col) {{ position: sticky; top: 3.75rem;
    align-self: flex-start; z-index: 1; }}

/* Plot frame */
.st-key-plot_frame {{ border: 1px solid #353A40; border-radius: 4px; padding: 6px;
                      background: #24282C; }}

/* Empty state */
.pd-empty-title {{ font-family: 'Barlow Semi Condensed', 'Barlow', sans-serif; font-weight: 600;
                   font-size: 2rem; color: #F4F2ED; margin: 2.5rem 0 0.6rem; }}
.pd-empty ol {{ color: #B9BDC2; font-size: 1.05rem; line-height: 1.9; margin: 0 0 1.4rem 1.2rem;
                padding: 0; }}
</style>
""",
    unsafe_allow_html=True,
)


def heading(text: str, note: str = ""):
    st.markdown(f"<div class='pd-h'>{html.escape(text)}</div>"
                + (f"<div class='pd-note'>{note}</div>" if note else ""), unsafe_allow_html=True)


def rule():
    st.markdown("<hr class='pd-rule'>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------
ss = st.session_state
DEFAULTS = {
    "image_bytes": None,
    "image_name": None,
    "cal_px": {k: None for k in CAL_KEYS},  # calibration points, in original-image pixels
    "datasets": [],                          # [{"name", "color", "points": [(px, py), ...]}]
    "active": 0,
    "last_click": None,                      # last click event handled (avoids repeats on rerun)
    "color_counter": 0,
    "editor_version": 0,                     # bump to rebuild the data editor from the points
    "uploader_version": 0,
    "data_version": 0,                       # bumped whenever any point changes
    "downloaded_version": -1,                # data_version at the last CSV download
    "cur_mode": "origin",                    # what the next click on the plot sets
    "mode_version": 0,                       # bump to redraw the mode selector with cur_mode
    "pending_reset": False,
    "show_next_dialog": False,
    "zoom": 1,
    "rotation": 0.0,
    "sort_x": False,
    "csv_name": "",
    "pending_rotation": None,               # auto-straighten angle, applied before the slider is drawn
}
for _k, _v in DEFAULTS.items():
    if _k not in ss:
        ss[_k] = _v


def touch():
    """Call whenever points change."""
    ss.data_version += 1


def set_mode(mode):
    ss.cur_mode = mode
    ss.mode_version += 1


def new_dataset(name=""):
    color = PALETTE[ss.color_counter % len(PALETTE)]
    ss.color_counter += 1
    ss.datasets.append({"name": name or f"Dataset {len(ss.datasets) + 1}", "color": color, "points": []})
    ss.active = len(ss.datasets) - 1
    ss.editor_version += 1


def request_reset():
    """Clear all work. Applied at the top of the next run, before widgets are drawn."""
    ss.pending_reset = True


def set_image(name, data):
    ss.image_bytes = data
    ss.image_name = name
    request_reset()


def clear_image():
    ss.image_bytes = None
    ss.image_name = None
    request_reset()


if ss.pending_reset:
    ss.pending_reset = False
    ss.cal_px = {k: None for k in CAL_KEYS}
    ss.datasets = []
    ss.color_counter = 0
    ss.active = 0
    ss.last_click = None
    ss.data_version = 0
    ss.downloaded_version = -1
    ss.uploader_version += 1
    ss.editor_version += 1
    ss["rotation"] = 0.0
    ss["zoom"] = 1
    ss["csv_name"] = ""
    set_mode("origin")
    new_dataset()

if ss.pending_rotation is not None:
    ss["rotation"] = ss.pending_rotation
    ss.pending_rotation = None


# --------------------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=4)
def load_image(file_bytes: bytes) -> Image.Image:
    """Open png/jpg/gif/tiff (colour or greyscale) as an RGB image."""
    img = Image.open(io.BytesIO(file_bytes))
    img.seek(0)                                   # first frame of animated gif / multipage tiff
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(img, dtype=np.float64)     # 16-bit / float greyscale -> 8-bit
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo + 1e-12) * 255
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    if img.mode in ("RGBA", "LA", "P", "PA"):
        img = img.convert("RGBA")                 # flatten transparency onto white
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")                     # greyscale -> RGB so coloured markers show


@st.cache_data(show_spinner=False, max_entries=8)
def rotated_image(file_bytes: bytes, angle: float) -> Image.Image:
    img = load_image(file_bytes)
    if angle == 0:
        return img
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))


class Rotation:
    """Maps between original-image pixels and pixels of the straightened (rotated) view.

    Points are always stored in original-image pixels, so straightening the view
    never moves or deletes any clicked point.
    """

    def __init__(self, orig_size, rot_size, angle_deg):
        a = math.radians(angle_deg)
        self.c0 = np.array(orig_size, dtype=float) / 2
        self.c1 = np.array(rot_size, dtype=float) / 2
        # PIL rotates counter-clockwise on screen; image y points down
        self.R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])

    def to_view(self, p):
        return self.c1 + self.R @ (np.asarray(p, dtype=float) - self.c0)

    def to_orig(self, q):
        return self.c0 + self.R.T @ (np.asarray(q, dtype=float) - self.c1)


# --------------------------------------------------------------------------------------
# Calibration maths (affine; linear or log on each axis)
# --------------------------------------------------------------------------------------
def to_axis_space(value, is_log):
    if is_log:
        if value <= 0:
            raise ValueError("Log axes need values greater than zero.")
        return math.log10(value)
    return value


def from_axis_space(t, is_log):
    return 10 ** t if is_log else t


def get_calibration(cal_vals, x_log, y_log):
    """Build the pixel <-> data mapping. Raises ValueError with a readable message."""
    o = np.array(ss.cal_px["origin"], dtype=float)
    px = np.array(ss.cal_px["xaxis"], dtype=float)
    py = np.array(ss.cal_px["yaxis"], dtype=float)
    M = np.column_stack([px - o, py - o])
    if abs(np.linalg.det(M)) < 1e-6:
        raise ValueError("The three calibration points lie on one line. Click them again.")
    x0, x1 = to_axis_space(cal_vals["x0"], x_log), to_axis_space(cal_vals["x1"], x_log)
    y0, y1 = to_axis_space(cal_vals["y0"], y_log), to_axis_space(cal_vals["y1"], y_log)
    if x1 == x0:
        raise ValueError("The x-axis end value must differ from the origin x value.")
    if y1 == y0:
        raise ValueError("The y-axis end value must differ from the origin y value.")
    return {"o": o, "M": M, "Minv": np.linalg.inv(M), "x0": x0, "x1": x1,
            "y0": y0, "y1": y1, "x_log": x_log, "y_log": y_log}


def pixel_to_data(cal, p):
    u, v = cal["Minv"] @ (np.asarray(p, dtype=float) - cal["o"])
    tx = cal["x0"] + u * (cal["x1"] - cal["x0"])
    ty = cal["y0"] + v * (cal["y1"] - cal["y0"])
    return from_axis_space(tx, cal["x_log"]), from_axis_space(ty, cal["y_log"])


def data_to_pixel(cal, x, y):
    u = (to_axis_space(x, cal["x_log"]) - cal["x0"]) / (cal["x1"] - cal["x0"])
    v = (to_axis_space(y, cal["y_log"]) - cal["y0"]) / (cal["y1"] - cal["y0"])
    p = cal["o"] + cal["M"] @ np.array([u, v])
    return float(p[0]), float(p[1])


# --------------------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------------------
def build_csv(datasets, cal, x_label, y_label) -> str:
    """Row 1: dataset names. Row 2: axis labels. Rows 3+: x, y values (blank-padded)."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(sum([[d["name"], ""] for d in datasets], []))
    w.writerow([x_label, y_label] * len(datasets))
    values = [[pixel_to_data(cal, p) for p in display_points(d, cal)] for d in datasets]
    for i in range(max((len(v) for v in values), default=0)):
        row = []
        for v in values:
            row += [f"{v[i][0]:.6g}", f"{v[i][1]:.6g}"] if i < len(v) else ["", ""]
        w.writerow(row)
    return out.getvalue()


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
@st.cache_resource
def marker_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def render_view(view_img, rot, crop_box):
    """Crop (zoom), scale to RENDER_WIDTH and draw calibration + data markers."""
    left, top, _, _ = crop_box
    view = view_img.crop(crop_box)
    scale = RENDER_WIDTH / view.width
    h = max(1, int(round(view.height * scale)))
    view = view.resize((RENDER_WIDTH, h), Image.LANCZOS if scale < 1 else Image.BICUBIC)
    draw = ImageDraw.Draw(view)
    font = marker_font(17)

    def to_screen(p):
        q = rot.to_view(p)
        return (q[0] - left) * scale, (q[1] - top) * scale

    # Calibration axes and crosshairs
    if ss.cal_px["origin"] is not None:
        o = to_screen(ss.cal_px["origin"])
        for k in ("xaxis", "yaxis"):
            if ss.cal_px[k] is not None:
                draw.line([o, to_screen(ss.cal_px[k])], fill=CAL_COLOR, width=2)
    for k in CAL_KEYS:
        if ss.cal_px[k] is not None:
            x, y = to_screen(ss.cal_px[k])
            draw.line([(x - 11, y), (x + 11, y)], fill=CAL_COLOR, width=3)
            draw.line([(x, y - 11), (x, y + 11)], fill=CAL_COLOR, width=3)
            draw.text((x + 9, y + 5), MODE_LABELS[k], fill=CAL_COLOR, font=font,
                      stroke_width=3, stroke_fill="white")

    # Data points: inactive datasets first so the active one is drawn on top
    r = 6
    order = [i for i in range(len(ss.datasets)) if i != ss.active] + [ss.active]
    for i in order:
        if i >= len(ss.datasets):
            continue
        d = ss.datasets[i]
        for p in d["points"]:
            x, y = to_screen(p)
            if -r <= x <= RENDER_WIDTH + r and -r <= y <= h + r:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=d["color"],
                             outline="black" if i == ss.active else "white", width=2)
    return view, scale


# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# After-download dialog
# --------------------------------------------------------------------------------------
def on_download():
    ss.downloaded_version = ss.data_version
    ss.show_next_dialog = True


@st.dialog("CSV downloaded", width="medium")
def next_step_dialog():
    st.markdown("Your data is saved. Upload another graph, remove this one, or keep working on it.")
    new_file = st.file_uploader(
        "Upload a new image (replaces this one)",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
        key=f"dialog_uploader_{ss.uploader_version}",
    )
    if new_file is not None:
        data = new_file.getvalue()
        try:
            load_image(data)
        except Exception:  # noqa: BLE001
            st.error("That file couldn't be opened as an image. Try a png, jpg, gif or tiff.")
        else:
            set_image(new_file.name, data)
            st.rerun()
    c1, c2 = st.columns(2)
    if c1.button("Remove image", use_container_width=True):
        clear_image()
        st.rerun()
    if c2.button("Keep working", type="primary", use_container_width=True):
        st.rerun()


def csv_file_name(raw: str) -> str:
    """Turn what the user typed into a safe file name ending in .csv."""
    name = (raw or "").strip()
    if name.lower().endswith(".csv"):
        name = name[:-4].strip()
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip(" .")
    return f"{name or 'digitized_data'}.csv"


def auto_straighten_angle():
    """Rotation (degrees, counter-clockwise) that makes the clicked axes level and upright.

    Averages the tilt of the x-axis (origin -> x-axis end) and of the y-axis
    (origin -> y-axis end), so one slightly-off click has less effect.
    """
    o = np.array(ss.cal_px["origin"], dtype=float)
    vx = np.array(ss.cal_px["xaxis"], dtype=float) - o
    vy = np.array(ss.cal_px["yaxis"], dtype=float) - o
    # Image y points down, so flip it to get the on-screen counter-clockwise angle
    tilt_x = math.degrees(math.atan2(-vx[1], vx[0]))
    tilt_y = math.degrees(math.atan2(-vy[1], vy[0])) - 90.0
    tilts = [((t + 180) % 360) - 180 for t in (tilt_x, tilt_y)]
    angle = -sum(tilts) / len(tilts)
    if abs(angle) < 0.25:          # already straight; ignore click-to-click jitter
        return 0.0
    return round(min(15.0, max(-15.0, angle)), 1)


def display_points(d, cal):
    """Points in the order shown in the table and the CSV."""
    if ss.sort_x and cal is not None:
        return sorted(d["points"], key=lambda p: pixel_to_data(cal, p)[0])
    return list(d["points"])


# ======================================================================================
# Page
# ======================================================================================
TITLE_HTML = ("<div class='pd-title'>Plot Digitizer</div>"
              "<div class='pd-subtitle'>Turn a picture of a graph back into numbers.</div>")

# ---------------------------------- No image yet -------------------------------------
if ss.image_bytes is None:
    st.markdown(TITLE_HTML, unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown(
            "<div class='pd-empty'><div class='pd-empty-title'>Upload a graph to digitize</div>"
            "<ol><li>Upload a png, jpg, gif or tiff, in colour or greyscale.</li>"
            "<li>Click the origin, the end of the x-axis and the end of the y-axis.</li>"
            "<li>Click the data points, with one dataset for each line.</li>"
            "<li>Download the CSV.</li></ol></div>",
            unsafe_allow_html=True,
        )
        up = st.file_uploader(
            "Image file", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
            key=f"uploader_{ss.uploader_version}", label_visibility="collapsed",
        )
        if up is not None:
            data = up.getvalue()
            try:
                load_image(data)
            except Exception:  # noqa: BLE001
                st.error("That file couldn't be opened as an image. Try a png, jpg, gif or tiff.")
            else:
                set_image(up.name, data)
                st.rerun()
    st.stop()

# ---------------------------------- Header -------------------------------------------
total_points = sum(len(d["points"]) for d in ss.datasets)
can_replace = total_points == 0 or ss.downloaded_version == ss.data_version

h1, h2, h3 = st.columns([5, 3, 1.4], vertical_alignment="center")
h1.markdown(TITLE_HTML, unsafe_allow_html=True)
h2.markdown(f"<div class='pd-file'>Working on <b>{html.escape(ss.image_name or '')}</b></div>",
            unsafe_allow_html=True)
h3.button(
    "Remove image", on_click=clear_image, disabled=not can_replace, use_container_width=True,
    help="Remove this graph to upload another." if can_replace
    else "Download the CSV first. You can remove this graph once your data is saved.",
)
st.write("")

left, right = st.columns([3, 2], gap="large")

# ---------------------------------- Right: controls ----------------------------------
with right:
    # Axes and calibration
    heading("Axes")
    c1, c2 = st.columns(2)
    x_label = c1.text_input("X-axis label", value="x").strip() or "x"
    y_label = c2.text_input("Y-axis label", value="y").strip() or "y"
    x_log = c1.toggle("Logarithmic x-axis")
    y_log = c2.toggle("Logarithmic y-axis")
    c1, c2 = st.columns(2)
    x0 = c1.number_input("Origin x", value=1.0 if x_log else 0.0, format="%g")
    y0 = c2.number_input("Origin y", value=1.0 if y_log else 0.0, format="%g")
    x1 = c1.number_input("X-axis end", value=100.0 if x_log else 10.0, format="%g",
                         help="The x value at the point you clicked as the end of the x-axis.")
    y1 = c2.number_input("Y-axis end", value=100.0 if y_log else 10.0, format="%g",
                         help="The y value at the point you clicked as the end of the y-axis.")
    cal_vals = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
    if st.button("Redo calibration", disabled=not any(ss.cal_px.values()),
                 help="Clears the three calibration clicks. Your data points are kept."):
        ss.cal_px = {k: None for k in CAL_KEYS}
        set_mode("origin")
        st.rerun()

    cal, cal_error = None, None
    if all(ss.cal_px[k] is not None for k in CAL_KEYS):
        try:
            cal = get_calibration(cal_vals, x_log, y_log)
        except ValueError as e:
            cal_error = str(e)

    rule()

    # Datasets
    heading("Datasets", "Use one dataset for each line on the graph. New clicks go to the selected one.")
    if ss.datasets:
        ss.active = min(ss.active, len(ss.datasets) - 1)
        d = ss.datasets[ss.active]
        labels = [f"{ds['name']}, {len(ds['points'])} point{'s' if len(ds['points']) != 1 else ''}"
                  for ds in ss.datasets]
        # Rebuild the list whenever a name or point count changes, so the selection is kept
        radio_key = f"active_radio_{ss.editor_version}_{abs(hash(tuple(labels))) % 10**8}"
        rename_key = f"rename_{ss.active}_{ss.editor_version}"
        # Show each dataset's plot colour in the list and on the name box
        css = [f".st-key-{rename_key} [data-testid='stTextInputRootElement'], "
               f".st-key-{rename_key} [data-baseweb='input'] "
               f"{{ border-left: 6px solid {d['color']} !important; }}"]
        for i, ds in enumerate(ss.datasets):
            css.append(
                f".st-key-{radio_key} [role='radiogroup'] > :nth-child({i + 1}) "
                f"[data-testid='stMarkdownContainer'] p::before {{ content: ''; display: inline-block; "
                f"width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; "
                f"background: {ds['color']}; box-shadow: 0 0 0 1px rgba(255,255,255,0.35); }}")
        st.markdown(f"<style>{' '.join(css)}</style>", unsafe_allow_html=True)
        choice = st.radio("Selected dataset", options=list(range(len(ss.datasets))),
                          index=ss.active, format_func=lambda i: labels[i], key=radio_key,
                          label_visibility="collapsed")
        if choice is not None and choice != ss.active:
            ss.active = choice
            ss.editor_version += 1
            st.rerun()
        new_name = st.text_input("Name", value=d["name"], key=rename_key)
        if new_name.strip() and new_name.strip() != d["name"]:
            d["name"] = new_name.strip()
            st.rerun()

        b1, b2, b3 = st.columns(3)
        if b1.button("Undo last point", use_container_width=True, disabled=not d["points"]):
            d["points"].pop()
            touch()
            ss.editor_version += 1
            st.rerun()
        if b2.button("Clear points", use_container_width=True, disabled=not d["points"]):
            d["points"].clear()
            touch()
            ss.editor_version += 1
            st.rerun()
        if b3.button("Delete dataset", use_container_width=True):
            if d["points"]:
                touch()
            ss.datasets.pop(ss.active)
            ss.active = max(0, ss.active - 1)
            ss.editor_version += 1
            st.rerun()
    else:
        st.markdown("<div class='pd-note'>There are no datasets. Add one to start clicking points.</div>",
                    unsafe_allow_html=True)

    with st.form("add_dataset", clear_on_submit=True, border=False):
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        nm = c1.text_input("New dataset", placeholder=f"Dataset {len(ss.datasets) + 1}")
        if c2.form_submit_button("Add dataset", use_container_width=True):
            new_dataset(nm.strip())
            if cal is not None:
                set_mode("data")
            st.rerun()

    rule()

    # Data table and export
    heading("Data")
    if cal_error:
        st.error(cal_error)
    elif cal is None:
        st.markdown("<div class='pd-note'>Values appear here once the origin and both axis ends "
                    "are clicked.</div>", unsafe_allow_html=True)
    if cal is not None and ss.datasets:
        st.toggle("Sort by increasing x", key="sort_x",
                  help="Orders the rows in the table and the CSV by their x value.")
        d = ss.datasets[ss.active]
        xl, yl = (x_label, y_label) if x_label != y_label else (f"{x_label}, x", f"{y_label}, y")
        st.markdown(f"<div class='pd-note'>Values for <b>{html.escape(d['name'])}</b>. Edit a number, "
                    "or add or delete a row, and the point on the graph follows.</div>",
                    unsafe_allow_html=True)
        shown = display_points(d, cal)
        df = pd.DataFrame([pixel_to_data(cal, p) for p in shown], columns=[xl, yl])
        edited = st.data_editor(
            df, num_rows="dynamic", use_container_width=True, hide_index=True,
            key=f"editor_{ss.active}_{ss.editor_version}_{int(ss.sort_x)}",
            column_config={xl: st.column_config.NumberColumn(format="%.6g"),
                           yl: st.column_config.NumberColumn(format="%.6g")},
        )
        try:
            clean = edited.dropna()
            new_pts = [data_to_pixel(cal, float(a), float(b)) for a, b in clean.itertuples(index=False)]
            changed = len(new_pts) != len(shown) or any(
                abs(a[0] - b[0]) > 1e-6 or abs(a[1] - b[1]) > 1e-6 for a, b in zip(new_pts, shown))
            if changed:
                d["points"] = new_pts
                touch()
                ss.editor_version += 1
                st.rerun()
        except (ValueError, TypeError):
            st.error("That value can't be used. A logarithmic axis needs numbers greater than zero.")

        csv_text = build_csv(ss.datasets, cal, x_label, y_label)
        rows = list(csv.reader(io.StringIO(csv_text)))
        st.markdown("<div class='pd-note' style='margin-top:0.6rem'>Every dataset, as it will appear "
                    "in the CSV:</div>", unsafe_allow_html=True)
        cols = [f"{rows[0][j - j % 2]}: {lab}" for j, lab in enumerate(rows[1])]
        seen = {}
        for j, c in enumerate(cols):            # keep column names unique so the table renders
            seen[c] = seen.get(c, 0) + 1
            if seen[c] > 1:
                cols[j] = f"{c} [{seen[c]}]"
        preview = pd.DataFrame(rows[2:], columns=cols)
        st.dataframe(preview, hide_index=True, use_container_width=True,
                     height=min(320, 38 + 35 * max(1, len(preview))))
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        raw_name = c1.text_input("File name", key="csv_name", placeholder="digitized_data",
                                 help="Saved as a .csv file. Leave blank to use digitized_data.")
        c2.download_button(
            "Download CSV", data=csv_text, file_name=csv_file_name(raw_name), mime="text/csv",
            type="primary", use_container_width=True, on_click=on_download,
            disabled=total_points == 0,
        )
    else:
        st.button("Download CSV", type="primary", use_container_width=True, disabled=True,
                  help="Calibrate the axes and click some points first.")

# ---------------------------------- Left: plot ---------------------------------------
with left, st.container(key="plot_col"):
    instruction_area = st.container()
    mode_area = st.container()
    image_area = st.container()
    view_area = st.container()

    # View controls sit below the plot but are read first, since the plot depends on them
    with view_area:
        c1, c2 = st.columns(2)
        zoom = c1.select_slider("Zoom", options=[1, 1.5, 2, 3, 4, 6, 8], key="zoom",
                                format_func=lambda z: f"{z:g}x")
        rotation = c2.slider("Straighten", -15.0, 15.0, step=0.1, key="rotation", format="%.1f°",
                             help="Rotates the view only. Points you have clicked stay where "
                                  "they are, and the calibration already corrects for a "
                                  "tilted scan.")
        c2.markdown(
            "<div class='pd-note'>" + (
                "Straightened automatically from your axes. Drag to straighten manually."
                if all(ss.cal_px[k] is not None for k in CAL_KEYS) else
                "The graph straightens automatically once the axes are set. "
                "Drag to straighten manually.") + "</div>",
            unsafe_allow_html=True)
        if zoom > 1:
            c1, c2 = st.columns(2)
            pan_x = c1.slider("Move left or right", 0.0, 1.0, 0.5, 0.01)
            pan_y = c2.slider("Move up or down", 0.0, 1.0, 0.5, 0.01)
        else:
            pan_x = pan_y = 0.5

    original = load_image(ss.image_bytes)
    view_img = rotated_image(ss.image_bytes, float(rotation))
    rot = Rotation(original.size, view_img.size, float(rotation))
    W, H = view_img.size
    vw, vh = W / zoom, H / zoom
    l0, t0 = (W - vw) * pan_x, (H - vh) * pan_y
    crop_box = (int(round(l0)), int(round(t0)), int(round(l0 + vw)), int(round(t0 + vh)))

    # Step selector: doubles as the progress tracker (finished steps get a tick)
    def step_label(m):
        done = (ss.cal_px[m] is not None) if m != "data" else total_points > 0
        return f"{MODES.index(m) + 1}. {MODE_LABELS[m]}" + ("  ✓" if done else "")

    sig = "".join("1" if ss.cal_px[k] is not None else "0" for k in CAL_KEYS) + str(int(total_points > 0))
    with mode_area:
        picked = st.segmented_control(
            "Next click sets", MODES, default=ss.cur_mode, required=True,
            format_func=step_label, key=f"mode_{ss.mode_version}_{sig}",
        )
        if picked is not None and picked != ss.cur_mode:
            ss.cur_mode = picked
        mode = ss.cur_mode

    with instruction_area:
        if mode == "origin":
            title = "Click the origin"
            helptext = ("Click where the axes meet, or any point whose x and y you know, "
                        "and enter those values as <b>Origin x</b> and <b>Origin y</b>.")
        elif mode == "xaxis":
            title = "Click the end of the x-axis"
            helptext = ("Pick a labelled tick far along the x-axis, level with the origin, "
                        "and enter its value as <b>X-axis end</b>.")
        elif mode == "yaxis":
            title = "Click the end of the y-axis"
            helptext = ("Pick a labelled tick high up the y-axis, in line with the origin, "
                        "and enter its value as <b>Y-axis end</b>.")
        else:
            title = "Click each data point"
            if ss.datasets:
                ad = ss.datasets[ss.active]
                helptext = (f"Each click adds a point to <span class='pd-dot' style='background:{ad['color']}'>"
                            f"</span><b>{html.escape(ad['name'])}</b>.")
            else:
                helptext = "Add a dataset first."
            missing = [MODE_LABELS[k].lower() for k in CAL_KEYS if ss.cal_px[k] is None]
            if missing:
                helptext += (f"<br><span class='pd-warn'>The {' and '.join(missing)} still need "
                             "clicking before values can be worked out.</span>")
            elif cal_error:
                helptext += f"<br><span class='pd-warn'>{html.escape(cal_error)}</span>"
        st.markdown(
            f"<div class='pd-instruction-wrap'><span class='pd-instruction'>{title}</span></div>"
            f"<div class='pd-help'>{helptext}</div>",
            unsafe_allow_html=True,
        )

    # Plot with markers, and click handling
    with image_area:
        with st.container(key="plot_frame"):
            view, scale = render_view(view_img, rot, crop_box)
            click = streamlit_image_coordinates(view, key="plot", width="stretch", cursor="crosshair")
        if click is not None:
            event = (click.get("x"), click.get("y"), click.get("unix_time"))
            if event != ss.last_click:
                ss.last_click = event
                fx = view.width / (click.get("width") or view.width)
                fy = view.height / (click.get("height") or view.height)
                q = (crop_box[0] + click["x"] * fx / scale, crop_box[1] + click["y"] * fy / scale)
                p = tuple(float(v) for v in rot.to_orig(q))
                if mode == "data":
                    if not ss.datasets:
                        new_dataset()
                    ss.datasets[ss.active]["points"].append(p)
                    touch()
                    ss.editor_version += 1
                else:
                    ss.cal_px[mode] = p
                    remaining = [k for k in CAL_KEYS if ss.cal_px[k] is None]
                    set_mode(remaining[0] if remaining else "data")
                    if not remaining:
                        ss.pending_rotation = auto_straighten_angle()
                st.rerun()

st.write("")
with st.expander("How to use the digitizer"):
    st.markdown(
        """
**Calibrate.** Click the origin, the end of the x-axis and the end of the y-axis, in that
order. The highlighted instruction above the graph always says what the next click does.
Type the real values of those three points under Axes. Points far apart give the best accuracy.
The magenta lines show the axes you set.

**Logarithmic axes.** Switch on a logarithmic axis for semi-log or log-log graphs. Values on a
logarithmic axis must be greater than zero, for example 1 and 1000.

**Tilted scans.** The calibration corrects for a rotated scan as long as the three points sit on
the real axes. Once the axes are set, the graph is straightened automatically to match them;
drag Straighten to adjust it by hand. Straightening only changes the view.

**Datasets.** Add one dataset for each line. Each has its own colour, and the selected dataset's
points have a black outline.

**Zoom.** Zoom in and move around the graph with the sliders below it to click precisely.

**Editing.** Change a number in the Data table and the point on the graph moves to match.
Switch on *Sort by increasing x* to order the rows by x in the table and the CSV.

**Another graph.** After you download the CSV you can upload another graph or remove this one.
"""
    )

# Show the "what next" dialog after a CSV download
if ss.show_next_dialog:
    ss.show_next_dialog = False
    next_step_dialog()
