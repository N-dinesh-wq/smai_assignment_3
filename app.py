import streamlit as st
import cv2
import numpy as np
import tempfile

# ==========================================
# 1. MATHEMATICAL AVERAGING FUNCTIONS
# ==========================================
def make_coordinates(image, line_parameters):
    """Calculates the x1, y1, x2, y2 coordinates for a given slope and intercept."""
    slope, intercept = line_parameters
    y1 = image.shape[0]             # Bottom of the image
    y2 = int(y1 * 0.6)              # 60% up the image (Matches our ROI top)
    
    # x = (y - b) / m
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

def average_slope_intercept(image, lines):
    """Groups lines into left/right lanes, averages them, and outputs single solid lines."""
    left_fit = []
    right_fit = []
    
    if lines is None:
        return None
        
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # Prevent divide by zero errors if a line is perfectly vertical
        if x1 == x2: 
            continue
            
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]
        
        # Left lane lines tilt toward the right (negative slope in image space)
        # Right lane lines tilt toward the left (positive slope in image space)
        # We use a 0.3 threshold to ignore horizontal noise
        if slope < -0.3:
            left_fit.append((slope, intercept))
        elif slope > 0.3:
            right_fit.append((slope, intercept))
            
    averaged_lines = []
    # If we found left lane segments, average them
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        averaged_lines.append(make_coordinates(image, left_fit_average))
    # If we found right lane segments, average them
    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        averaged_lines.append(make_coordinates(image, right_fit_average))
        
    return averaged_lines

# ==========================================
# 2. THE CORE PROCESSING PIPELINE
# ==========================================
def process_frame(frame):
    # Step A: Preprocessing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # Step B: Region of Interest (Trapezoid)
    height, width = edges.shape
    roi_top_width_pct = 0.4
    roi_height_pct = 0.6
    
    left_bottom = [100, height]
    right_bottom = [width - 100, height]
    left_top = [int(width * (0.5 - roi_top_width_pct/2)), int(height * (1 - roi_height_pct))]
    right_top = [int(width * (0.5 + roi_top_width_pct/2)), int(height * (1 - roi_height_pct))]
    
    polygons = np.array([left_bottom, right_bottom, right_top, left_top], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [polygons], 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    # Step C: Hough Transform
    lines = cv2.HoughLinesP(masked_edges, 2, np.pi/180, 100, np.array([]), 40, 5)
    
    # Step D: Average the Lines (NEW)
    averaged_lines = average_slope_intercept(frame, lines)
    
    # Step E: Draw Solid Lines
    line_image = np.zeros_like(frame)
    if averaged_lines is not None:
        for line in averaged_lines:
            x1, y1, x2, y2 = line
            # Drawing thick Red lines (BGR: 0, 0, 255)
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 0, 255), 15)
            
    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

# ==========================================
# 3. THE STREAMLIT UI
# ==========================================
st.set_page_config(page_title="SMAI: T5.5 Lane Detector", layout="wide")

st.title("🛣️ Road Safety & Traffic Vision (T5.5)")
st.subheader("Lane-Line Detector with Polyfit Extrapolation")

with st.sidebar:
    st.info("This app uses Canny Edge Detection, Hough Transform, and Linear Regression to detect and extrapolate lanes from video feeds.")
    st.markdown("---")
    st.write("**Project Tier:** Tier 1")
    st.write("**Submission:** Assignment 3 [2025-26]")

uploaded_video = st.file_uploader("Upload a Dashcam Video Clip", type=["mp4", "mov", "avi"])

if uploaded_video:
    # 1. Setup Temporary Files
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_video.read())
    
    vf = cv2.VideoCapture(tfile.name)
    
    # 2. Setup Video Writer for Saving
    fps = vf.get(cv2.CAP_PROP_FPS)
    width = int(vf.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vf.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create a temporary output path
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for MP4
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    video_placeholder = st.empty()
    st.info("Processing... The download link will appear when finished.")

    # 3. The Processing Loop
    while vf.isOpened():
        ret, frame = vf.read()
        if not ret:
            break
        
        processed_frame = process_frame(frame)
        
        # Save frame to the output file
        out.write(processed_frame)
        
        # Display frame in app
        processed_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(processed_rgb, use_container_width=True)

    # 4. Cleanup and Download
    vf.release()
    out.release()
    
    st.success("✅ Video processing complete!")
    
    # Provide the download button
    with open(output_path, "rb") as file:
        st.download_button(
            label="Download Processed Video",
            data=file,
            file_name="lane_detected_output.mp4",
            mime="video/mp4"
        )

    vf.release()
    st.success("Video processing complete!")