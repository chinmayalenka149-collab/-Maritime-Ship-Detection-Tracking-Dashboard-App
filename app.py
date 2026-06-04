import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import cv2
from PIL import Image
import os
import base64
import html
import tempfile
import folium
from folium.plugins import MarkerCluster

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Maritime Ship Detection & Tracking Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CACHED DATA LOADING ---
@st.cache_data
def load_data(file_path):
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        # Clean columns if necessary
        df['timestamp_utc'] = pd.to_datetime(
            df['timestamp_utc'],
            errors='coerce',
            format='%d-%m-%Y %H:%M',
            dayfirst=True,
        )
        return df
    return None

# Attempt to load dataset automatically if in the same folder
DATA_FILENAME = "airbus_ship_detection_dataset.csv"
df = load_data(DATA_FILENAME)

# --- MAP IMAGE HELPERS ---
SHIP_IMAGE_QUERIES = {
    "Bulk Carrier": "bulk-carrier,ship",
    "Cargo": "cargo-ship",
    "Container": "container-ship",
    "Ferry": "ferry,ship",
    "Fishing": "fishing-boat",
    "Military": "naval-ship",
    "Tanker": "oil-tanker,ship",
    "Tug": "tugboat",
    "Yacht": "yacht,boat",
    "Unknown": "ship,ocean",
}

SHIP_TYPE_COLORS = {
    "Bulk Carrier": "darkblue",
    "Cargo": "blue",
    "Container": "cadetblue",
    "Ferry": "green",
    "Fishing": "orange",
    "Military": "darkred",
    "Tanker": "purple",
    "Tug": "red",
    "Yacht": "pink",
    "Unknown": "gray",
}


def first_available_value(row, column_names):
    for column_name in column_names:
        if column_name in row.index and pd.notna(row[column_name]) and str(row[column_name]).strip():
            return str(row[column_name]).strip()
    return None


@st.cache_data(show_spinner=False)
def encode_local_image(image_path):
    if not image_path or not os.path.exists(image_path):
        return None

    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        success, encoded = cv2.imencode(".jpg", image)
        if not success:
            return None
        image_bytes = base64.b64encode(encoded.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{image_bytes}"
    except Exception:
        return None


def get_ship_image_source(row):
    explicit_image = first_available_value(
        row,
        [
            "ship_image_url",
            "image_url",
            "thumbnail_url",
            "photo_url",
            "satellite_chip_url",
        ],
    )
    if explicit_image:
        return explicit_image, "Dataset image"

    local_chip = first_available_value(row, ["image_chip_file", "chip_file", "image_file"])
    encoded_chip = encode_local_image(local_chip)
    if encoded_chip:
        return encoded_chip, "Local detection chip"

    ship_type = row.get("ship_type", "Unknown")
    query = SHIP_IMAGE_QUERIES.get(ship_type, SHIP_IMAGE_QUERIES["Unknown"])
    return f"https://loremflickr.com/520/320/{query}", "Representative real ship photo"


def fmt_value(value, suffix="", decimals=2, fallback="Unknown"):
    if pd.isna(value):
        return fallback
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:.{decimals}f}{suffix}"
    return f"{value}{suffix}"


def build_ship_popup(row):
    image_src, image_label = get_ship_image_source(row)
    vessel_name = row.get("vessel_name")
    if pd.isna(vessel_name) or not str(vessel_name).strip():
        vessel_name = "Unknown vessel"

    ship_type = row.get("ship_type", "Unknown")
    confidence = row.get("confidence_level", "Unknown")
    ais_state = "Matched" if bool(row.get("ais_matched", False)) else "Not matched"

    return f"""
    <div style="width: 310px; font-family: Arial, sans-serif;">
        <img src="{html.escape(image_src)}"
             style="width: 100%; height: 175px; object-fit: cover; border-radius: 6px; margin-bottom: 8px;"
             alt="{html.escape(str(ship_type))} image">
        <div style="font-size: 15px; font-weight: 700; margin-bottom: 3px;">
            {html.escape(str(vessel_name))}
        </div>
        <div style="font-size: 12px; color: #5f6b7a; margin-bottom: 8px;">
            {html.escape(str(image_label))}
        </div>
        <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
            <tr><td><b>Detection</b></td><td>{html.escape(str(row.get("detection_id", "Unknown")))}</td></tr>
            <tr><td><b>Type</b></td><td>{html.escape(str(ship_type))}</td></tr>
            <tr><td><b>Class</b></td><td>{html.escape(str(row.get("vessel_class", "Unknown")))}</td></tr>
            <tr><td><b>Speed</b></td><td>{fmt_value(row.get("speed_knots"), " kn", 1)}</td></tr>
            <tr><td><b>Heading</b></td><td>{fmt_value(row.get("heading_deg"), " deg", 0)}</td></tr>
            <tr><td><b>Confidence</b></td><td>{html.escape(str(confidence))} ({fmt_value(row.get("confidence_score"), "", 3)})</td></tr>
            <tr><td><b>AIS</b></td><td>{ais_state}</td></tr>
        </table>
    </div>
    """


def render_tracking_map(map_df):
    valid_map_df = map_df.dropna(subset=["latitude", "longitude"]).copy()
    if valid_map_df.empty:
        st.info("No valid coordinates available for the selected filters.")
        return

    center = [valid_map_df["latitude"].mean(), valid_map_df["longitude"].mean()]
    tracking_map = folium.Map(
        location=center,
        zoom_start=3,
        tiles=None,
        control_scale=True,
    )

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Satellite imagery",
        overlay=False,
        control=True,
    ).add_to(tracking_map)
    folium.TileLayer("OpenStreetMap", name="Street map", control=True).add_to(tracking_map)

    marker_cluster = MarkerCluster(name="Ship detections").add_to(tracking_map)

    for _, row in valid_map_df.iterrows():
        lat = row["latitude"]
        lon = row["longitude"]
        ship_type = row.get("ship_type", "Unknown")
        marker_color = SHIP_TYPE_COLORS.get(ship_type, "gray")

        if pd.notna(row.get("anchor_lat")) and pd.notna(row.get("anchor_lon")):
            folium.PolyLine(
                locations=[(row["anchor_lat"], row["anchor_lon"]), (lat, lon)],
                color="#1f77b4",
                weight=1.5,
                opacity=0.45,
                tooltip="AIS drift / tracking offset",
            ).add_to(tracking_map)

        popup = folium.Popup(build_ship_popup(row), max_width=340)
        tooltip_name = row.get("vessel_name")
        if pd.isna(tooltip_name) or not str(tooltip_name).strip():
            tooltip_name = row.get("detection_id", "Ship detection")

        folium.Marker(
            location=[lat, lon],
            popup=popup,
            tooltip=f"{tooltip_name} | {ship_type}",
            icon=folium.Icon(color=marker_color, icon="ship", prefix="fa"),
        ).add_to(marker_cluster)

    bounds = valid_map_df[["latitude", "longitude"]].values.tolist()
    if len(bounds) > 1:
        tracking_map.fit_bounds(bounds, padding=(24, 24))

    folium.LayerControl(collapsed=False).add_to(tracking_map)

    temp_html = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp_file:
            temp_html = tmp_file.name
        tracking_map.save(temp_html)
        st.iframe(temp_html, width="stretch", height=660)
    finally:
        if temp_html and os.path.exists(temp_html):
            os.remove(temp_html)

# --- SIDEBAR PANEL ---
st.sidebar.title("🚢 Navigation & Filters")
st.sidebar.markdown("---")

# File uploader fallback
uploaded_file = st.sidebar.file_uploader("Upload custom dataset (CSV)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['timestamp_utc'] = pd.to_datetime(
        df['timestamp_utc'],
        errors='coerce',
        format='%d-%m-%Y %H:%M',
        dayfirst=True,
    )

if df is None:
    st.warning("Please place 'airbus_ship_detection_dataset.csv' in the same folder or upload it via the sidebar.")
    st.stop()

# Interactive Filter Controls
regions = ["All"] + sorted(df['region'].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Filter by Region", regions)

ship_types = ["All"] + sorted(df['ship_type'].dropna().unique().tolist())
selected_ship_type = st.sidebar.multiselect("Filter by Ship Type", ship_types, default="All")

confidence_levels = ["All"] + sorted(df['confidence_level'].dropna().unique().tolist())
selected_conf = st.sidebar.selectbox("Filter by Confidence Level", confidence_levels)

# --- DATA FILTERING LOGIC ---
filtered_df = df.copy()
if selected_region != "All":
    filtered_df = filtered_df[filtered_df['region'] == selected_region]

if selected_ship_type and "All" not in selected_ship_type:
    filtered_df = filtered_df[filtered_df['ship_type'].isin(selected_ship_type)]

if selected_conf != "All":
    filtered_df = filtered_df[filtered_df['confidence_level'] == selected_conf]

# --- MAIN APP LAYOUT ---
st.title("🛰️ Maritime Ship Detection & Tracking Dashboard")
st.markdown("An interactive platform for visualizing space-borne ship detection analytics, geospatial tracking, and AIS telemetry verification.")

# Top Row KPI Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(label="Total Targets Detected", value=len(filtered_df))
with kpi2:
    ais_match_rate = (filtered_df['ais_matched'].sum() / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
    st.metric(label="AIS Verification Rate", value=f"{ais_match_rate:.1f}%")
with kpi3:
    avg_speed = filtered_df['speed_knots'].mean() if len(filtered_df) > 0 else 0
    st.metric(label="Avg Vessel Speed", value=f"{avg_speed:.1f} knots")
with kpi4:
    high_conf = (filtered_df['confidence_level'] == 'High').sum()
    st.metric(label="High-Confidence Targets", value=high_conf)

# Tab Selection Navigation
tab_map, tab_analytics, tab_viewer = st.tabs([
    "🗺️ Geospatial Tracking Map", 
    "📊 Analytics Dashboard", 
    "🔍 Ship Target Detection Viewer"
])

# --- TAB 1: GEOSPATIAL MAP TRACKING ---
with tab_map:
    st.subheader("Global Vessel Trajectory and Tracking Coordinates")
    st.markdown("Satellite-backed tracking map with clustered detections, AIS drift lines, and ship image popups.")
    
    if not filtered_df.empty:
        st.caption("Click any marker to inspect the vessel image, metadata, confidence score, and AIS tracking offset.")
        render_tracking_map(filtered_df)
    else:
        st.info("No geospatial data available for the selected filters.")

# --- TAB 2: ANALYTICS DASHBOARD ---
with tab_analytics:
    st.subheader("Data Distribution & Satellite Analytics")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("**Distribution of Detected Ship Types**")
        type_counts = filtered_df['ship_type'].value_counts().reset_index()
        fig_type = px.bar(type_counts, x='ship_type', y='count', color='ship_type', 
                          labels={'count': 'Number of Detections', 'ship_type': 'Ship Category'})
        st.plotly_chart(fig_type, width="stretch")
        
    with col_chart2:
        st.markdown("**Vessel Size Analysis: Length vs. Width**")
        fig_scatter = px.scatter(filtered_df, x="length_m", y="width_m", color="vessel_class",
                                 hover_data=["ship_type", "speed_knots"],
                                 labels={'length_m': 'Length (m)', 'width_m': 'Width (m)'})
        st.plotly_chart(fig_scatter, width="stretch")

    col_chart3, col_chart4 = st.columns(2)
    with col_chart3:
        st.markdown("**Radar Backscatter ($dB$) vs. Confidence Score**")
        fig_backscatter = px.scatter(filtered_df, x="backscatter_db", y="confidence_score", color="confidence_level",
                                     labels={'backscatter_db': 'Backscatter Intensity (dB)', 'confidence_score': 'Confidence Score'})
        st.plotly_chart(fig_backscatter, width="stretch")
        
    with col_chart4:
        st.markdown("**Vessel Speed (Knots) Distribution**")
        fig_hist = px.histogram(filtered_df, x="speed_knots", nbins=20, color_discrete_sequence=['#00CC96'],
                                labels={'speed_knots': 'Speed (Knots)'})
        st.plotly_chart(fig_hist, width="stretch")

# --- TAB 3: DETECTION CHIP VIEWER ---
with tab_viewer:
    st.subheader("Target Inspection Panel")
    
    if filtered_df.empty:
        st.info("No targets found matching filters.")
    else:
        selected_id = st.selectbox("Select a Detection ID to Inspect:", filtered_df['detection_id'].unique())
        target_row = filtered_df[filtered_df['detection_id'] == selected_id].iloc[0]
        
        detail_col, img_col = st.columns([2, 3])
        
        with detail_col:
            st.markdown(f"### Target Metadata: `{selected_id}`")
            st.markdown(f"**Vessel Identifier:** {target_row['vessel_name'] if pd.notna(target_row['vessel_name']) else 'Unknown/Unregistered'}")
            st.markdown(f"**Ship Type:** `{target_row['ship_type']}` ({target_row['vessel_class']})")
            st.markdown(f"**Satellite Platform:** {target_row['satellite_id']} ({target_row['imaging_mode']} Mode)")
            st.markdown(f"**Coordinates:** Long {target_row['longitude']:.4f}° , Lat {target_row['latitude']:.4f}°")
            st.markdown(f"**Speed & Heading:** {target_row['speed_knots']} knots at {target_row['heading_deg']}°")
            st.markdown(f"**AIS Telemetry Match:** {'✅ Matched' if target_row['ais_matched'] else '❌ No AIS Broadcast Data'}")
            st.markdown(f"**Confidence Score:** `{target_row['confidence_score']:.3f}`")
            
        with img_col:
            st.markdown("**Imagery Target Frame View**")
            
            # Fetch bounding boxes
            x1, y1, x2, y2 = int(target_row['bbox_x1_px']), int(target_row['bbox_y1_px']), int(target_row['bbox_x2_px']), int(target_row['bbox_y2_px'])
            img_file = target_row['image_chip_file']
            
            # Check if file exists, if not construct a synthetic high-tech radar chip image
            if os.path.exists(img_file):
                img = cv2.imread(img_file)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                # Create a synthetic image canvas based on bounding box constraints
                canvas_w = max(x2, 512) + 60
                canvas_h = max(y2, 512) + 60
                
                # Generate custom ocean backscatter texture matrix
                np.random.seed(x1 + y1) # Persistent random seed for the same detection
                base_noise = np.random.normal(loc=40, scale=8, size=(canvas_h, canvas_w, 3)).astype(np.uint8)
                # Apply blur to simulate sea surface noise conditions
                img = cv2.GaussianBlur(base_noise, (5, 5), 0)
                
                # Synthetic ship signature blob inside bounding box
                box_w = x2 - x1
                box_h = y2 - y1
                cv2.ellipse(img, ((x1+x2)//2, (y1+y2)//2), (box_w//3, box_h//2), int(target_row['heading_deg']), 0, 360, (200, 240, 255), -1)
                img = cv2.GaussianBlur(img, (3, 3), 0)
            
            # Draw primary tracking crosshairs & bounding boxes
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 50, 50), 3)
            label_text = f"{target_row['ship_type']} ({target_row['confidence_level']})"
            cv2.putText(img, label_text, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 50, 50), 2)
            
            # Display image in Streamlit
            st.image(img, width="stretch", caption=f"Chip Viewport Simulation for file: {img_file}")

# --- FOOTER ---
st.markdown("---")
st.caption("Developed for Local Execution via VS Code. Fully compatible with free OpenStreetMap rendering toolchains.")
