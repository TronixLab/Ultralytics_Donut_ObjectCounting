import cv2                              # import cv2 for image processing
import numpy as np                      # import numpy for mask polygons
from ultralytics import solutions       # import solutions from ultralytics for object counting

# Read the video file and get the first frame
cap = cv2.VideoCapture("video dataset.mp4")

#  Check if the video file was opened successfully
assert cap.isOpened(), "Error reading video file"

# Get the original video dimensions
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, 
                                       cv2.CAP_PROP_FRAME_HEIGHT, 
                                       cv2.CAP_PROP_FPS))
print(f"Video Resolution: {w}x{h}, FPS: {fps}")

# Define the region points for counting objects crossing a line
region_points = [(1431, 1856), (1718, 873)]  

# Create a VideoWriter object to save the output video
video_writer = cv2.VideoWriter("object_counting_output.avi",
                               cv2.VideoWriter_fourcc(*"mp4v"),
                               fps, (w, h))

# Initialize object counter object
counter = solutions.ObjectCounter(
    show=False,                     # display is handled below
    region=region_points,           # pass region points
    model="yolo26n.pt",             # specify the YOLO model to use
    show_in=True,                   # Display in counts
    line_width=3                    # Adjust the line width for bounding boxes and text display
)

# Fit video frame to screen size for display
try:
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
    screen_w = ctypes.windll.user32.GetSystemMetrics(0)
    screen_h = ctypes.windll.user32.GetSystemMetrics(1)
except Exception:
    screen_w, screen_h = 1920, 1080 
    print("Failed to get screen metrics. Using default values.")

# Calculate the scaling factor to fit the video frame within the screen dimensions
scale = min(1.0, screen_w / w, screen_h / h)
display_size = (max(1, int(w * scale)), max(1, int(h * scale)))
window_name = "Object Counting"
    
 
# Process video frames
while cap.isOpened():
    success, im0 = cap.read()

    # Check if the frame was read successfully
    if not success:
        print("Video frame is empty or processing is complete.")
        break

    # Process the frame using the object counter
    results = counter(im0)

    # Display the results
    print(results)

    # ObjectCounter only draws boxes, so overlay the segmentation masks manually
    out_im = results.plot_im
    masks = getattr(counter.tracks, "masks", None)
    if masks is not None:
        overlay = out_im.copy()
        for poly in masks.xy:
            pts = np.asarray(poly, dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(overlay, [pts], (0, 255, 0))
                cv2.polylines(out_im, [pts], True, (0, 255, 0), 3)
        out_im = cv2.addWeighted(overlay, 0.4, out_im, 0.6, 0)

    # Write the processed frame to the output video
    video_writer.write(out_im)
    
    # Resize the frame for display if necessary and show it in a window
    display_frame = cv2.resize(out_im, display_size) if scale < 1.0 else out_im
    
    # Display the frame in a window
    cv2.imshow(window_name, display_frame)
    
    # Press 'q' to quit (adjust waitKey delay for playback speed)
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# Release resources 
cap.release()
video_writer.release()
cv2.destroyAllWindows()

