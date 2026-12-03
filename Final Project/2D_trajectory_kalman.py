"""2D Kalman tracking using the detector from detect_dense.py.

Run: python 2D_trajectory_kalman_last.py [sequence_directory]
Default: 4_circle next to this script. Reads rectified_left/*.png.
The detector is included here; no separate detection script needs to be run.
A first pass computes dense flow and template matches, then the Kalman video
is displayed and saved as video/result.mp4. The cleaned binary motion mask
is also saved as video/detection_mask.mp4, even when SHOW_MOTION_MASK is False.
video/boxes.npy stores the boxes
(frame index, x, y, width, height; -1 for missing boxes).
"""

from pathlib import Path
import re
import sys
import cv2
import numpy as np

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else BASE_DIR / '4_circle'
INPUT_DIR = DIR / 'rectified_left'
OUTPUT_DIR = DIR / 'video'
FPS = 30.0
TRAJECTORY_HEIGHT = 415
STATE_HEADER_HEIGHT = 165
SHOW_MOTION_MASK = True

# Detection parameters from detect_dense.py.
SCALE = 0.5            # flow is computed at this image scale (Farneback is slow at full size)
MIN_MOTION_PX = 1.0    # flow magnitude (in full-size pixels) above which a pixel counts as moving
MIN_AREA_PX = 1500     # blobs smaller than this (full-size pixels) are noise
MIN_AREA, MAX_AREA = MIN_AREA_PX, float('inf')
MIN_WIDTH_PX, MAX_WIDTH_PX = 0, float('inf')
MIN_HEIGHT_PX, MAX_HEIGHT_PX = 0, float('inf')

# Stricter size limits for the obstacle sequence (full-size pixels).
if DIR.name == '2_obstacle':
    MIN_AREA, MAX_AREA = 17000, 550000
    MIN_WIDTH_PX, MAX_WIDTH_PX = 50, 300
    MIN_HEIGHT_PX, MAX_HEIGHT_PX = 50, 300

OPEN_KERNEL = 5        # removes small specks
CLOSE_KERNEL = 25      # joins the robot's parts into one blob

# Farneback reports spurious flow on dark, textureless areas near the image border
# (e.g. the bottom-right floor corner in 2_obstacle) although the pixels barely change.
# A blob only counts if the mean grey-level change between the two frames inside it is
# above this. Measured on 2_obstacle: false blobs <= 1.3, real robot >= 4.1.
MIN_INTENSITY_DIFF = 2.5

# The robot drives on the floor, so it never touches the top of the image. Blobs that do
# are the thin top-edge glitch strips (2_obstacle frames 3-4, 3_curved_bend frames 87-88).
TOP_MARGIN_PX = 5

# When there are several blobs, pick the one closest to the last detection instead of the
# largest, as long as that detection is at most this many frames old. Otherwise: largest.
MAX_FRAMES_SINCE_LAST = 10

# --- Gap filling for frames where the robot is visible but not moving --------------------
# Optical flow only sees motion. When the robot stands still (e.g. the first ~40 frames
# of 3_curved_bend, or when it stops to turn) we follow it with template matching from
# the nearest flow detection, frame by frame, forward and backward.
SEARCH_MARGIN_PX = 30    # search window around the previous box
MIN_MATCH_SCORE = 0.6    # TM_CCOEFF_NORMED threshold for accepting a template match
# A match also has to differ from the empty scene, otherwise the tracker could lock onto
# the background once the robot has left / is hidden. Background = per-pixel median over
# the sequence (the robot moves, so the median is the empty scene).
MIN_BG_DIFF = 15.0       # mean |patch - background| grey levels inside the box
BG_STEP = 5              # use every BG_STEP-th frame for the median
BORDER_PX = 3            # don't start a template from a box cut off by the image border

FARNEBACK_PARAMS = dict(
    pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
)


def update(x, P, Z, H, R):
    y = Z - np.dot(H, x)
    S = np.dot(H, np.dot(P, H.T)) + R
    K = np.dot(P, np.dot(H.T, np.linalg.pinv(S)))
    x = x + np.dot(K, y)
    P = np.dot((np.eye(6) - np.dot(K, H)), P)
    return [x, P]


def predict(x, P, F, u):
    x = np.dot(F, x) + u
    P = np.dot(F, np.dot(P, F.T))
    return [x, P]


def prep(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (5, 5), 0)


def motion_mask(gray1, gray2):
    """Returns the full-size binary motion mask and the flow magnitude."""
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, **FARNEBACK_PARAMS)
    mag = np.linalg.norm(flow, axis=2) / SCALE  # back to full-size pixels
    mask = (mag > MIN_MOTION_PX).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OPEN_KERNEL, OPEN_KERNEL), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((CLOSE_KERNEL, CLOSE_KERNEL), np.uint8))

    full_size = (int(round(gray1.shape[1] / SCALE)), int(round(gray1.shape[0] / SCALE)))
    mask = cv2.resize(mask, full_size, interpolation=cv2.INTER_NEAREST)
    mag = cv2.resize(mag, full_size, interpolation=cv2.INTER_LINEAR)
    return mask, mag


def intensity_change(contour, diff):
    """Mean absolute grey-level difference between the two frames inside the blob."""
    blob = np.zeros(diff.shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    return float(diff[blob > 0].mean())


def box_center(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2])


def valid_detection_size(box):
    """Check full-size bounding boxes, including template matches."""
    if box is None:
        return False
    if DIR.name != '2_obstacle':
        return True
    _, _, width, height = box
    return (MIN_WIDTH_PX <= width <= MAX_WIDTH_PX
            and MIN_HEIGHT_PX <= height <= MAX_HEIGHT_PX
            and MIN_AREA <= width * height <= MAX_AREA)


def detect(mask, diff, last_box=None):
    """Bounding box (x, y, w, h) of the real moving blob, or None.

    diff: full-size absolute difference of the two grey frames, used to reject
    blobs where the flow says "moving" but the pixels did not actually change.
    last_box: a recent detection. If given, the blob closest to it is chosen,
    otherwise the largest blob.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [
        c for c in contours
        if MIN_AREA <= cv2.contourArea(c) <= MAX_AREA
        and intensity_change(c, diff) >= MIN_INTENSITY_DIFF
    ]
    boxes = [cv2.boundingRect(c) for c in contours]
    areas = [cv2.contourArea(c) for c in contours]
    candidates = [
        (b, a) for b, a in zip(boxes, areas)
        if b[1] > TOP_MARGIN_PX
        and valid_detection_size(b)
    ]
    if not candidates:
        return None
    if last_box is None:
        return max(candidates, key=lambda ba: ba[1])[0]
    last = box_center(last_box)
    return min(candidates, key=lambda ba: np.linalg.norm(box_center(ba[0]) - last))[0]


def touches_border(box, shape):
    x, y, w, h = box
    return x <= BORDER_PX or y <= BORDER_PX or x + w >= shape[1] - BORDER_PX or y + h >= shape[0] - BORDER_PX


def match_template(gray, template, prev_box, background):
    """Find template near prev_box in gray. Returns (box, score, bg_diff) or None."""
    x, y, w, h = prev_box
    H, W = gray.shape
    x0, y0 = max(0, x - SEARCH_MARGIN_PX), max(0, y - SEARCH_MARGIN_PX)
    x1, y1 = min(W, x + w + SEARCH_MARGIN_PX), min(H, y + h + SEARCH_MARGIN_PX)
    window = gray[y0:y1, x0:x1]
    if window.shape[0] < h or window.shape[1] < w:
        return None
    res = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    box = (x0 + mx, y0 + my, w, h)
    bx, by = box[0], box[1]
    bg_diff = float(np.abs(gray[by:by + h, bx:bx + w].astype(np.float32)
                           - background[by:by + h, bx:bx + w]).mean())
    return box, score, bg_diff


def track_through_gap(frames, start_idx, start_box, step, stop_idx, boxes, background, gray_at):
    """Follow the robot from a flow detection at start_idx in direction step (+1/-1)
    until stop_idx (exclusive) or the match is no longer trusted. Fills boxes in place."""
    if not valid_detection_size(start_box) or touches_border(start_box, background.shape):
        return
    prev_gray, prev_box = gray_at(frames[start_idx]), start_box
    i = start_idx + step
    while i != stop_idx and boxes[i] is None:
        gray = gray_at(frames[i])
        x, y, w, h = prev_box
        template = prev_gray[y:y + h, x:x + w]
        m = match_template(gray, template, prev_box, background)
        if (m is None or not valid_detection_size(m[0])
                or m[1] < MIN_MATCH_SCORE or m[2] < MIN_BG_DIFF):
            if m is not None:
                print(f"  frame {i}: template stop (score={m[1]:.2f}, bg_diff={m[2]:.1f})")
            return
        boxes[i] = m[0]
        prev_gray, prev_box = gray, m[0]
        i += step


def dense_detections(paths):
    """Run detect_dense.py flow detection and bidirectional template gap filling.

    Boxes use exactly the same frame order as the Kalman loop. A complete pass
    is required because stationary frames can use a later flow detection.
    """
    def gray_at(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read {path}')
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    first = cv2.imread(str(paths[0]))
    if first is None:
        raise ValueError(f'Cannot read {paths[0]}')
    frame_size = first.shape[:2]
    prev_gray = prep(first)
    prev_full = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    flow_boxes = [None] * len(paths)
    last_box, last_frame = None, None
    print('Computing dense-flow detections ...')
    for i, path in enumerate(paths[1:], start=1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read {path}')
        if image.shape[:2] != frame_size:
            raise ValueError('All images must have the same size')
        gray = prep(image)
        full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask, _ = motion_mask(prev_gray, gray)
        mask = mask[:frame_size[0], :frame_size[1]]
        recent = (last_box if last_frame is not None
                  and i - last_frame <= MAX_FRAMES_SINCE_LAST else None)
        box = detect(mask, cv2.absdiff(full, prev_full), recent)
        if box is not None:
            last_box, last_frame = box, i
        flow_boxes[i] = box
        prev_gray, prev_full = gray, full
        if i % 50 == 0:
            print(f'  Flow: {i}/{len(paths) - 1}')

    print('Building background and filling stationary gaps ...')
    background = np.median(
        np.stack([gray_at(path) for path in paths[::BG_STEP]]), axis=0
    ).astype(np.float32)
    boxes = list(flow_boxes)
    detected = [i for i, box in enumerate(flow_boxes) if box is not None]
    for k, i in enumerate(detected):
        nxt = detected[k + 1] if k + 1 < len(detected) else len(paths)
        track_through_gap(paths, i, flow_boxes[i], +1, nxt,
                          boxes, background, gray_at)
        prv = detected[k - 1] if k > 0 else -1
        track_through_gap(paths, i, flow_boxes[i], -1, prv,
                          boxes, background, gray_at)

    # Validate every measurement before passing it to Kalman.
    boxes = [box if valid_detection_size(box) else None for box in boxes]

    rows = [(i, *box) if box is not None else (i, -1, -1, -1, -1)
            for i, box in enumerate(boxes)]
    np.save(str(OUTPUT_DIR / 'boxes.npy'), np.asarray(rows, dtype=np.int32))
    print(f'Detections ready: {sum(box is not None for box in boxes)}/{len(paths)} frames')
    return boxes


def draw_trajectories(width, height, measured, predicted):
    panel = np.zeros((TRAJECTORY_HEIGHT, width, 3), dtype=np.uint8)
    scale_x = (width - 30) / max(1, width - 1)
    scale_y = (TRAJECTORY_HEIGHT - STATE_HEADER_HEIGHT - 30) / max(1, height - 1)

    def to_panel(point):
        return (int(round(15 + point[0] * scale_x)),
                int(round(STATE_HEADER_HEIGHT + 15 + point[1] * scale_y)))

    for points, color, thickness in ((predicted, (0, 165, 255), 5),
                                     (measured, (0, 255, 0), 2)):
        for start, end in zip(points, points[1:]):
            if start is not None and end is not None:
                cv2.line(panel, to_panel(start), to_panel(end), color, thickness,
                         cv2.LINE_AA)
        if points and points[-1] is not None:
            cv2.circle(panel, to_panel(points[-1]), 4, color, -1)
    return panel


def draw_state(frame, measured_position, measured_velocity, state):
    # Camera detections are measurements, not independent ground truth.
    def pair(values):
        if values is None:
            return 'N/A'
        return f'({values[0]:.1f}, {values[1]:.1f})'

    estimated_position = state[:2, 0] if state is not None else None
    estimated_velocity = state[2:4, 0] if state is not None else None
    columns = [
        (['Detected',
          'Pos [px]: ' + pair(measured_position),
          'Vel [px/s]: ' + pair(measured_velocity)], (0, 255, 0)),
        (['Predicted',
          'Pos [px]: ' + pair(estimated_position),
          'Vel [px/s]: ' + pair(estimated_velocity)], (0, 165, 255)),
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = frame.shape[:2]
    padding = 8
    thickness = 2
    column_width = width // 2
    text_width = max(cv2.getTextSize(text, font, 1, thickness)[0][0]
                     for lines, _ in columns for text in lines)
    scale = min(0.95, max(1, column_width - 3 * padding) / text_width)
    (_, text_height), baseline = cv2.getTextSize('Ag', font, scale, thickness)
    line_height = text_height + baseline + 8
    cv2.rectangle(frame, (padding, padding),
                  (width - padding, height - padding),
                  (20, 20, 20), -1)
    for column, (lines, color) in enumerate(columns):
        for row, text in enumerate(lines):
            cv2.putText(frame, text,
                        (2 * padding + column * column_width,
                         padding + text_height + row * line_height),
                        font, scale, color, thickness, cv2.LINE_AA)


def main():
    paths = sorted(INPUT_DIR.glob('*.png'), key=lambda p: [
        int(s) if s.isdigit() else s.lower()
        for s in re.split(r'(\d+)', p.name)])
    if len(paths) < 2:
        raise ValueError(f'At least 2 images are required in {INPUT_DIR}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    boxes = dense_detections(paths)

    dt = 1 / FPS
    # State: [x, y, vx, vy, ax, ay].
    F = np.array([[1, 0, dt, 0, dt**2/2, 0],
                  [0, 1, 0, dt, 0, dt**2/2],
                  [0, 0, 1, 0, dt, 0],
                  [0, 0, 0, 1, 0, dt],
                  [0, 0, 0, 0, 1, 0],
                  [0, 0, 0, 0, 0, 1]], dtype=float)
    F_occlusion = np.eye(6)
    F_occlusion[0, 2] = F_occlusion[1, 3] = dt
    H = np.array([[1, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0]], dtype=float)
    R = np.eye(2) * 100
    u = np.zeros((6, 1))
    state = None
    prediction_anchor = None
    previous_flow_gray = None
    writer = None
    mask_writer = None
    missed = 0
    frame_size = None
    measured_trajectory = []
    predicted_trajectory = []
    previous_measured_position = None

    try:
        for frame_index, path in enumerate(paths):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f'Cannot read {path}')
            height, width = frame.shape[:2]
            if writer is None:
                frame_size = (width, height)
                writer = cv2.VideoWriter(str(OUTPUT_DIR / 'result.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), FPS,
                                         (width, height + TRAJECTORY_HEIGHT))
                if not writer.isOpened():
                    raise RuntimeError('Cannot create the video')
                mask_writer = cv2.VideoWriter(
                    str(OUTPUT_DIR / 'detection_mask.mp4'),
                    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))
                if not mask_writer.isOpened():
                    raise RuntimeError('Cannot create the detection mask video')
                # Resize the full image and its panel to fit on the screen.
                # The video is saved at its original resolution.
                cv2.namedWindow('Motion and Kalman', cv2.WINDOW_NORMAL)
                display_scale = min(1.0, 1100 / width,
                                    750 / (height + TRAJECTORY_HEIGHT))
                cv2.resizeWindow('Motion and Kalman', round(width * display_scale),
                                 round((height + TRAJECTORY_HEIGHT) * display_scale))
                if SHOW_MOTION_MASK:
                    cv2.namedWindow('Motion mask', cv2.WINDOW_NORMAL)
                    cv2.resizeWindow('Motion mask', round(width * display_scale),
                                     round(height * display_scale))
            if (width, height) != frame_size:
                raise ValueError('All images must have the same size')
            box = boxes[frame_index]
            # The measurement is the center of the detect_dense bounding box.
            detection = None
            if box is not None:
                bx, by, bw, bh = box
                center = np.array([[bx + bw / 2], [by + bh / 2]], dtype=float)
                detection = (center, (bw, bh), bw * bh)
            gray = prep(frame)
            if previous_flow_gray is None:
                mask = np.zeros((height, width), dtype=np.uint8)
            else:
                mask, _ = motion_mask(previous_flow_gray, gray)
                mask = mask[:height, :width]
            # Save one mask per output frame; the first has no preceding frame.
            mask_writer.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
            if SHOW_MOTION_MASK:
                cv2.imshow('Motion mask', mask)
            previous_flow_gray = gray
            predicted_point = None

            if state is None:
                if detection is not None:
                    state = np.zeros((6, 1))
                    state[:2] = detection[0]
                    P = np.diag([100., 100., 10000., 10000., 10000., 10000.])
            else:
                old_state, old_P = state.copy(), P.copy()
                state[4:6] = 0
                state, P = predict(state, P, F_occlusion, u)
                if detection is not None:
                    if missed == 0:
                        state, P = predict(old_state, old_P, F, u)
                    state, P = update(state, P, detection[0], H, R)

            if detection is not None:
                # Store the latest detection with the velocity estimated by Kalman.
                prediction_anchor = state.copy()
                prediction_anchor[:2] = detection[0]
                cx, cy = detection[0][:, 0]
                w, h = detection[1]
                x0, y0 = int(cx - w/2), int(cy - h/2)
                x1, y1 = int(cx + w/2), int(cy + h/2)
                if x1 >= 0 and y1 >= 0 and x0 < width and y0 < height:
                    x0, y0 = max(0, x0), max(0, y0)
                    x1, y1 = min(width-1, x1), min(height-1, y1)
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    cv2.putText(frame, 'Detected', (x0, max(20, y0-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if state is not None:
                missed = missed + 1 if detection is None else 0
                # Always calculate from the latest detection without chaining
                # the drawn points. Without a detection, increase the elapsed time.
                next_F = F.copy() if detection is not None else F_occlusion.copy()
                if detection is None:
                    next_F[0, 2] = next_F[1, 3] = (missed + 1) * dt
                forecast = prediction_anchor.copy()
                if detection is None:
                    # Keep vx, vy from the latest detection, without acceleration.
                    forecast[4:6] = 0
                next_state, _ = predict(forecast, P.copy(), next_F, u)
                predicted_point = tuple(float(v) for v in next_state[:2, 0])
                px, py = (int(round(v)) for v in predicted_point)
                if 0 <= px < width and 0 <= py < height:
                    cv2.circle(frame, (px, py), 5, (0, 165, 255), -1)

            # Green trajectory: actual measurements; interrupted when there is no detection.
            measured_point = (tuple(float(v) for v in detection[0][:, 0])
                              if detection is not None else None)
            # Use consecutive frames only; do not invent a measured velocity
            # on initialization or across an occlusion.
            measured_velocity = None
            if measured_point is not None and previous_measured_position is not None:
                measured_velocity = (np.asarray(measured_point)
                                     - np.asarray(previous_measured_position)) / dt
            previous_measured_position = measured_point
            measured_trajectory.append(measured_point)
            predicted_trajectory.append(predicted_point)
            panel = draw_trajectories(width, height, measured_trajectory,
                                      predicted_trajectory)
            # Reserve a header above the lines for the kinematic values.
            draw_state(panel[35:STATE_HEADER_HEIGHT], measured_point,
                       measured_velocity, state)
            display = np.vstack((frame, panel))
            writer.write(display)
            cv2.imshow('Motion and Kalman', display)
            if cv2.waitKey(max(1, round(1000 / FPS))) & 0xFF in (27, ord('q')):
                break
    finally:
        if writer is not None:
            writer.release()
        if mask_writer is not None:
            mask_writer.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
