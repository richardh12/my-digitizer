import base64
import csv
import io
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
st.title("📈 Plot Digitizer")
st.caption("Extract x-y data from graph images, calibrate axes, and export your datasets to CSV.")

COLORS = ["#e63946", "#277da1", "#2a9d8f", "#f4a261", "#805ad5", "#d63384", "#6c757d", "#84a98c"]

# ---------- Session state ----------
def init_state():
    defaults = {
        "image": None,
        "image_width": None,
        "image_height": None,
        "calibration": {"origin": None, "x_ref": None, "y_ref": None},
        "click_mode": None,
        "datasets": [],
        "active_dataset": 0,
        "chart_key": 0,
        "calibrated": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()


def transformed_value(value: float, scale: str) -> float:
    value = float(value)
    if scale == "Logarithmic":
        if value <= 0:
            raise ValueError("Logarithmic axes require positive values.")
        return math.log10(value)
    return value


def get_calibration_values():
    return st.session_state.get("calibration_values", None)


def pixel_to_data(px: float, py: float) -> Tuple[float, float]:
    """Convert image pixel coordinates to graph coordinates using an affine basis."""
    c = st.session_state.calibration
    v = get_calibration_values()
    if not all(c[k] is not None for k in ("origin", "x_ref", "y_ref")) or v is None:
        raise ValueError("Calibrate all three reference points first.")

    ox, oy = c["origin"]
    xx, xy = c["x_ref"]
    yx, yy = c["y_ref"]
    tx0, ty0, tx1, ty1, uy0, uy1 = v
    matrix = np.array([[xx - ox, yx - ox], [xy - oy, yy - oy]], dtype=float)
    if abs(np.linalg.det(matrix)) < 1e-8:
        raise ValueError("Your calibration points are too close to a straight line. Select better reference points.")
    coeff = np.linalg.solve(matrix, np.array([px - ox, py - oy], dtype=float))
    tx = tx0 + coeff[0] * (tx1 - tx0)
    ty = uy0 + coeff[1] * (uy1 - uy0)
    xscale = st.session_state.x_scale
    yscale = st.session_state.y_scale
    x = 10 ** tx if xscale == "Logarithmic" else tx
    y = 10 ** ty if yscale == "Logarithmic" else ty
    return float(x), float(y)


def data_to_pixel(x: float, y: float) -> Tuple[float, float]:
    """Inverse transform used when a user edits values in the live table."""
    c = st.session_state.calibration
    v = get_calibration_values()
    ox, oy = c["origin"]
    xx, xy = c["x_ref"]
    yx, yy = c["y_ref"]
    tx0, ty0, tx1, ty1, uy0, uy1 = v
    tx = transformed_value(x, st.session_state.x_scale)
    ty = transformed_value(y, st.session_state.y_scale)
    dx = (tx - tx0) / (tx1 - tx0)
    dy = (ty - uy0) / (uy1 - uy0)
    return (float(ox + dx * (xx - ox) + dy * (yx - ox)),
            float(oy + dx * (xy - oy) + dy * (yy - oy)))


def image_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def make_annotated_image():
    """Return the source image with calibration and digitized points drawn over it."""
    image = st.session_state.image.copy().convert("RGB")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    cal = st.session_state.calibration
    for key, label, color in [
        ("origin", "O", "white"),
        ("x_ref", "X", "cyan"),
        ("y_ref", "Y", "yellow"),
    ]:
        if cal[key] is not None:
            x, y = cal[key]
            r = 7
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="black", width=2)
            draw.text((x+9, y-15), label, fill=color, stroke_width=2, stroke_fill="black")
    for ds in st.session_state.datasets:
        for point in ds["points"]:
            x, y = point["px"], point["py"]
            r = 5
            draw.ellipse((x-r, y-r, x+r, y+r), fill=ds["color"], outline="white", width=2)
    return image


def make_export_csv() -> str:
    """Create the two-header-row layout used by the supplied sample CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    if not st.session_state.datasets:
        writer.writerow(["No datasets"])
        return output.getvalue()
    first_row, second_row = [], []
    max_points = max((len(ds["points"]) for ds in st.session_state.datasets), default=0)
    for ds in st.session_state.datasets:
        first_row.extend([ds["name"], ""])
        second_row.extend([ds["x_label"], ds["y_label"]])
    writer.writerow(first_row)
    writer.writerow(second_row)
    for i in range(max_points):
        row = []
        for ds in st.session_state.datasets:
            if i < len(ds["points"]):
                row.extend([ds["points"][i]["x"], ds["points"][i]["y"]])
            else:
                row.extend(["", ""])
        writer.writerow(row)
    return output.getvalue()

# ---------- Sidebar: upload and settings ----------
with st.sidebar:
    st.header("1. Upload graph")
    uploaded = st.file_uploader("Choose a graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
    if uploaded is not None:
        try:
            raw_image = Image.open(uploaded)
            try:
                raw_image.seek(0)  # Use the first frame for animated GIFs / multi-page TIFFs.
            except EOFError:
                pass
            raw_image = ImageOps.exif_transpose(raw_image).convert("RGB")
            if st.session_state.image is None or st.session_state.get("uploaded_name") != uploaded.name:
                st.session_state.image = raw_image
                st.session_state.image_width, st.session_state.image_height = raw_image.size
                st.session_state.uploaded_name = uploaded.name
                st.session_state.calibration = {"origin": None, "x_ref": None, "y_ref": None}
                st.session_state.calibrated = False
                st.session_state.calibration_values = None
                st.session_state.datasets = []
                st.session_state.active_dataset = 0
                st.session_state.click_mode = None
                st.session_state.chart_key += 1
            st.success(f"Loaded {uploaded.name} ({raw_image.width} × {raw_image.height})")
        except Exception as exc:
            st.error(f"Could not open this image: {exc}")

    st.divider()
    st.header("2. Axis settings")
    x_label = st.text_input("X-axis label", value=st.session_state.get("x_label_input", "Time (s)"), key="x_label_input")
    y_label = st.text_input("Y-axis label", value=st.session_state.get("y_label_input", "Distance (m)"), key="y_label_input")
    x_scale = st.selectbox("X-axis scale", ["Linear", "Logarithmic"], key="x_scale")
    y_scale = st.selectbox("Y-axis scale", ["Linear", "Logarithmic"], key="y_scale")

    st.caption("For logarithmic axes, enter positive reference values only.")
    origin_x = st.number_input("Origin's x value", value=0.0, key="origin_x")
    origin_y = st.number_input("Origin's y value", value=0.0, key="origin_y")
    x_ref_value = st.number_input("Known x value at x-reference point", value=10.0, key="x_ref_value")
    y_ref_value = st.number_input("Known y value at y-reference point", value=10.0, key="y_ref_value")

    st.divider()
    st.header("3. Calibrate image")
    st.write("Choose a calibration button, then click the matching location on the image.")
    b1, b2, b3 = st.columns(3)
    if b1.button("Set origin", use_container_width=True):
        st.session_state.click_mode = "origin"
        st.session_state.chart_key += 1
    if b2.button("Set X ref", use_container_width=True):
        st.session_state.click_mode = "x_ref"
        st.session_state.chart_key += 1
    if b3.button("Set Y ref", use_container_width=True):
        st.session_state.click_mode = "y_ref"
        st.session_state.chart_key += 1
    if st.session_state.click_mode:
        st.info(f"Click the **{st.session_state.click_mode.replace('_', ' ')}** location on the image.")
    if st.button("Apply calibration", type="primary", use_container_width=True):
        cal = st.session_state.calibration
        if not all(cal[k] is not None for k in ("origin", "x_ref", "y_ref")):
            st.error("Select the origin, x-reference and y-reference points first.")
        else:
            try:
                tx0 = transformed_value(origin_x, x_scale)
                tx1 = transformed_value(x_ref_value, x_scale)
                ty0 = transformed_value(origin_y, y_scale)
                ty1 = transformed_value(y_ref_value, y_scale)
                if tx0 == tx1 or ty0 == ty1:
                    raise ValueError("Reference values must differ from the origin values.")
                mat = np.array([[cal["x_ref"][0]-cal["origin"][0], cal["y_ref"][0]-cal["origin"][0]],
                                [cal["x_ref"][1]-cal["origin"][1], cal["y_ref"][1]-cal["origin"][1]]])
                if abs(np.linalg.det(mat)) < 1e-8:
                    raise ValueError("The three calibration points cannot lie on one straight line.")
                st.session_state.calibration_values = (tx0, ty0, tx1, ty1, ty0, ty1)
                st.session_state.calibrated = True
                st.success("Calibration applied.")
            except ValueError as exc:
                st.error(str(exc))

# ---------- Main interface ----------
if st.session_state.image is None:
    st.info("Upload a graph image in the sidebar to begin. You can use the sample CSV's labels (Time (s), Distance (m)) or enter your own.")
    st.markdown("**Your uploaded example CSV contains Dataset 1 and Dataset 2, both using Time (s) and Distance (m).** The exported file will follow that same two-row header format.")
    st.stop()

st.subheader("Graph workspace")
if st.session_state.calibrated:
    st.success("Axes calibrated — select a dataset and click its points on the graph.")
elif st.session_state.click_mode:
    st.warning(f"Calibration mode: click to set {st.session_state.click_mode.replace('_', ' ')}.")
else:
    st.warning("Calibrate the three reference points before collecting data.")

# Dataset controls
left, right = st.columns([2, 1])
with left:
    new_name = st.text_input("New dataset name", value=f"Dataset {len(st.session_state.datasets)+1}", key="new_dataset_name")
with right:
    st.write("")
    st.write("")
    if st.button("＋ Add dataset", use_container_width=True):
        if new_name.strip():
            idx = len(st.session_state.datasets)
            st.session_state.datasets.append({"name": new_name.strip(), "x_label": x_label, "y_label": y_label,
                                               "color": COLORS[idx % len(COLORS)], "points": []})
            st.session_state.active_dataset = idx
            st.session_state.chart_key += 1
            st.rerun()
        else:
            st.error("Enter a dataset name.")

if st.session_state.datasets:
    names = [d["name"] for d in st.session_state.datasets]
    selected_name = st.selectbox("Active dataset", names, index=min(st.session_state.active_dataset, len(names)-1))
    st.session_state.active_dataset = names.index(selected_name)
    active = st.session_state.datasets[st.session_state.active_dataset]
    active["x_label"], active["y_label"] = x_label, y_label
    c1, c2, c3 = st.columns(3)
    if c1.button("↶ Undo last point", use_container_width=True, disabled=not active["points"]):
        active["points"].pop()
        st.rerun()
    if c2.button("Delete active dataset", use_container_width=True):
        st.session_state.datasets.pop(st.session_state.active_dataset)
        st.session_state.active_dataset = max(0, st.session_state.active_dataset - 1)
        st.session_state.chart_key += 1
        st.rerun()
    if c3.button("Clear all points", use_container_width=True, disabled=not active["points"]):
        active["points"] = []
        st.rerun()
else:
    st.info("Add your first dataset before clicking data points.")

# Clickable graph image. The component reports coordinates relative to the source image.
st.subheader("Click on the graph")
zoom_width = st.slider("Image zoom / display width", min_value=400, max_value=1600, value=900, step=50)
annotated = make_annotated_image()
click_result = streamlit_image_coordinates(
    annotated, width=zoom_width, key=f"image_click_{st.session_state.chart_key}"
)
if click_result is not None and click_result.get("x") is not None and click_result.get("y") is not None:
    px, py = float(click_result["x"]), float(click_result["y"])
    # Some component versions return display-space coordinates. Convert them back to source pixels.
    reported_width = float(click_result.get("width", zoom_width))
    reported_height = float(click_result.get("height", zoom_width * st.session_state.image_height / st.session_state.image_width))
    if reported_width > 0 and abs(reported_width - st.session_state.image_width) > 1:
        px *= st.session_state.image_width / reported_width
        py *= st.session_state.image_height / reported_height
    signature = (round(px, 2), round(py, 2), st.session_state.click_mode, st.session_state.active_dataset, st.session_state.chart_key)
    if signature != st.session_state.get("last_click_signature"):
        st.session_state.last_click_signature = signature
        if st.session_state.click_mode:
            st.session_state.calibration[st.session_state.click_mode] = (px, py)
            st.session_state.click_mode = None
            st.session_state.calibrated = False
            st.session_state.chart_key += 1
            st.rerun()
        elif st.session_state.calibrated and st.session_state.datasets:
            try:
                x, y = pixel_to_data(px, py)
                ds = st.session_state.datasets[st.session_state.active_dataset]
                ds["points"].append({"px": px, "py": py, "x": x, "y": y})
                st.session_state.chart_key += 1
                st.rerun()
            except (ValueError, np.linalg.LinAlgError) as exc:
                st.error(str(exc))

# Live editable table
if st.session_state.datasets:
    st.subheader("Digitized data")
    for index, ds in enumerate(st.session_state.datasets):
        with st.expander(f"{ds['name']} — {len(ds['points'])} points", expanded=(index == st.session_state.active_dataset)):
            table_df = pd.DataFrame(
                [{"x": p["x"], "y": p["y"]} for p in ds["points"]],
                columns=["x", "y"],
            )
            edited = st.data_editor(
                table_df,
                key=f"editor_{index}",
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "x": st.column_config.NumberColumn(ds["x_label"], format="%.8g"),
                    "y": st.column_config.NumberColumn(ds["y_label"], format="%.8g"),
                },
                hide_index=True,
            )
            st.caption("Add, edit, or delete rows here. The markers on the graph will update automatically.")
            if not edited.equals(table_df):
                updated_points = []
                try:
                    for _, row in edited.iterrows():
                        if pd.isna(row["x"]) or pd.isna(row["y"]):
                            continue
                        px, py = data_to_pixel(float(row["x"]), float(row["y"]))
                        updated_points.append({"px": px, "py": py, "x": float(row["x"]), "y": float(row["y"])})
                    ds["points"] = updated_points
                    st.session_state.chart_key += 1
                    st.rerun()
                except (ValueError, ZeroDivisionError) as exc:
                    st.error(f"Could not update markers from the edited table: {exc}")

st.divider()
st.subheader("Export")
if st.session_state.datasets:
    csv_text = make_export_csv()
    st.download_button("⬇ Download digitized data (CSV)", data=csv_text,
                       file_name="digitized_data.csv", mime="text/csv", type="primary")
    st.caption("The CSV contains two header rows: dataset names first, followed by the x- and y-axis labels. Shorter datasets are padded with empty cells.")
else:
    st.caption("Create at least one dataset to enable CSV export.")

with st.expander("How to use this app"):
    st.markdown("""
    1. Upload a graph image in the sidebar.
    2. Enter your x- and y-axis labels and choose linear or logarithmic scales.
    3. Enter the known coordinate values at the origin and at the two reference points.
    4. Click **Set origin**, then click the graph's origin. Repeat for **Set X ref** and **Set Y ref**.
    5. Click **Apply calibration**.
    6. Add a dataset, select it as active, and click the data points on the graph. Use Plotly's toolbar or mouse wheel/drag to zoom and pan.
    7. Undo points, delete datasets, or edit the live table. Download the CSV when finished.

    **Rotation:** Calibration uses the direction and spacing of both axis reference vectors, so slightly rotated or skewed scans can be digitized. For best results, choose reference points well separated from the origin.
    """)
