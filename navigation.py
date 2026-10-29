# =============================================================================
# VNAV C1 Pipeline — Visual Navigation System
# =============================================================================
# Full pipeline: YOLO11n + SegFormer/FastSCNN + Lite-Mono/MiDaS
#
# Usage:
#   python navigation.py                  # indoor mode (default)
#   python navigation.py --mode outdoor   # outdoor mode
#   python navigation.py --no-depth       # skip depth model
#   python navigation.py --no-seg         # skip segmentation model
#   python navigation.py --device cpu     # force CPU
#
# Models run at different frequencies to maintain real-time performance:
#   - YOLO:          every frame   (fast, ~5-25ms)
#   - Segmentation:  every 3rd     (medium, ~20-50ms)
#   - Depth:         every 5th     (heavy, ~30-80ms)
# =============================================================================

import sys
import os
import argparse

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
from utils.config import CFG, SEG_PROFILES, DEPTH_PROFILES
from utils.fps_counter import FPSCounter
from models.yolo_detector import YOLODetector
from models.path_segmentor import PathSegmentor
from models.depth_estimator import DepthEstimator
from core.decision_engine import NavigationDecisionEngine
from core.visualizer import NavigationVisualizer


def parse_args():
    parser = argparse.ArgumentParser(description="VNAV C1 Visual Navigation Pipeline")
    parser.add_argument("--mode", choices=["indoor", "outdoor"], default="indoor",
                        help="Environment mode: indoor (SegFormer/ADE20K) or outdoor (FastSCNN/Cityscapes)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="Compute device")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for cv2.VideoCapture")
    parser.add_argument("--seg-model", choices=list(SEG_PROFILES.keys()), default=None,
                        help="Override segmentation model profile")
    parser.add_argument("--depth-model", choices=list(DEPTH_PROFILES.keys()), default=None,
                        help="Override depth model profile (default: midas_small)")
    parser.add_argument("--no-seg", action="store_true",
                        help="Disable segmentation model (YOLO + Depth only)")
    parser.add_argument("--no-depth", action="store_true",
                        help="Disable depth model (YOLO + Segmentation only)")
    parser.add_argument("--yolo-only", action="store_true",
                        help="Run YOLO only (same behavior as original obj_det.py)")
    parser.add_argument("--seg-every", type=int, default=3,
                        help="Run segmentation every N frames (default: 3)")
    parser.add_argument("--depth-every", type=int, default=5,
                        help="Run depth every N frames (default: 5)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop automatically after N frames (0 = run until exit)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without OpenCV GUI window (for testing/benchmarking)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ---- Configure ----
    CFG.set_mode(args.mode)
    if args.seg_model:
        CFG.SEG_MODEL_NAME = args.seg_model
    if args.depth_model:
        CFG.DEPTH_MODEL_NAME = args.depth_model
    CFG.DEVICE = args.device
    CFG.CAMERA_INDEX = args.camera
    CFG.SEG_EVERY_N_FRAMES = args.seg_every
    CFG.DEPTH_EVERY_N_FRAMES = args.depth_every

    use_seg = not args.no_seg and not args.yolo_only
    use_depth = not args.no_depth and not args.yolo_only

    print("=" * 60)
    print("  VNAV C1 Pipeline - Visual Navigation System")
    print("=" * 60)
    print(f"  Mode:           {args.mode}")
    print(f"  Device:         {CFG.DEVICE}")
    print(f"  Camera:         {CFG.CAMERA_INDEX}")
    print(f"  YOLO:           [ON] (every frame)")
    print(f"  Segmentation:   {'[ON] (every ' + str(CFG.SEG_EVERY_N_FRAMES) + ' frames) - ' + CFG.SEG_MODEL_NAME if use_seg else '[OFF] disabled'}")
    print(f"  Depth:          {'[ON] (every ' + str(CFG.DEPTH_EVERY_N_FRAMES) + ' frames) - ' + CFG.DEPTH_MODEL_NAME if use_depth else '[OFF] disabled'}")
    print("=" * 60)

    # ---- Load Models ----
    print("\n[1/4] Loading YOLO detector...")
    detector = YOLODetector(
        weights=CFG.YOLO_WEIGHTS,
        imgsz=CFG.YOLO_IMGSZ,
        confidence=CFG.YOLO_CONFIDENCE,
        device=CFG.DEVICE,
    )

    segmentor = None
    if use_seg:
        print(f"\n[2/4] Loading segmentation model ({CFG.SEG_MODEL_NAME})...")
        try:
            segmentor = PathSegmentor(
                profile=CFG.seg_profile,
                device=CFG.DEVICE,
            )
        except (NotImplementedError, ImportError) as e:
            print(f"[WARNING] Segmentation not available: {e}")
            print("[WARNING] Continuing with YOLO only for path detection.")
            segmentor = None

    depth_estimator = None
    if use_depth:
        print(f"\n[3/4] Loading depth model ({CFG.DEPTH_MODEL_NAME})...")
        try:
            depth_estimator = DepthEstimator(
                profile=CFG.depth_profile,
                device=CFG.DEVICE,
            )
        except (NotImplementedError, ImportError) as e:
            print(f"[WARNING] Depth estimation not available: {e}")
            print("[WARNING] Continuing without depth.")
            depth_estimator = None

    print("\n[4/4] Initializing decision engine and visualizer...")
    engine = NavigationDecisionEngine(
        walkable_clear_threshold=CFG.WALKABLE_CLEAR_THRESHOLD,
        walkable_blocked_threshold=CFG.WALKABLE_BLOCKED_THRESHOLD,
        depth_danger_threshold=CFG.DEPTH_DANGER_THRESHOLD,
        block_height_ratio=CFG.BLOCK_HEIGHT_RATIO,
    )

    visualizer = NavigationVisualizer(
        show_seg_overlay=CFG.SHOW_SEG_OVERLAY,
        show_depth_minimap=CFG.SHOW_DEPTH_MINIMAP,
        show_lane_lines=CFG.SHOW_LANE_LINES,
        show_fps=CFG.SHOW_FPS,
        seg_overlay_alpha=CFG.SEG_OVERLAY_ALPHA,
    )

    fps = FPSCounter()

    # ---- Camera Loop ----
    print(f"\nOpening camera {CFG.CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CFG.CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check CAMERA_INDEX in config.")
        return

    # EXIT button (positioned below the banner & reason text)
    BTN_X1, BTN_Y1 = 15, 78
    BTN_X2, BTN_Y2 = 115, 112
    should_exit = False

    def handle_click(event, x, y, flags, param):
        nonlocal should_exit
        if event == cv2.EVENT_LBUTTONDOWN:
            if BTN_X1 <= x <= BTN_X2 and BTN_Y1 <= y <= BTN_Y2:
                should_exit = True

    if not args.headless:
        cv2.namedWindow(CFG.WINDOW_NAME)
        cv2.setMouseCallback(CFG.WINDOW_NAME, handle_click)

    frame_count = 0
    cached_seg_result = None
    cached_depth_result = None

    print("\n[READY] Pipeline running. Press 'q' or click EXIT to stop.\n")

    while True:
        fps.frame_start()

        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        height, width = frame.shape[:2]
        left_bound = int(width * CFG.LEFT_LANE_RATIO)
        right_bound = int(width * CFG.RIGHT_LANE_RATIO)

        # ---- Model 1: YOLO (every frame) ----
        fps.model_start("yolo")
        detections = detector.detect(frame)
        classified = detector.classify_detections(
            detections, width, height,
            CFG.LEFT_LANE_RATIO, CFG.RIGHT_LANE_RATIO,
            CFG.BLOCK_HEIGHT_RATIO,
        )
        fps.model_end("yolo")

        # ---- Model 2: Segmentation (every Nth frame) ----
        if segmentor is not None and frame_count % CFG.SEG_EVERY_N_FRAMES == 0:
            fps.model_start("seg")
            cached_seg_result = segmentor.segment(frame, left_bound, right_bound)
            fps.model_end("seg")

        # ---- Model 3: Depth (every Nth frame) ----
        if depth_estimator is not None and frame_count % CFG.DEPTH_EVERY_N_FRAMES == 0:
            fps.model_start("depth")
            cached_depth_result = depth_estimator.estimate(frame, left_bound, right_bound)
            fps.model_end("depth")

        # ---- Decision Engine ----
        nav_command = engine.decide(
            detections=detections,
            classified=classified,
            seg_result=cached_seg_result,
            depth_result=cached_depth_result,
            frame_width=width,
            frame_height=height,
        )

        fps.frame_end()
        frame_count += 1

        # ---- Visualization ----
        display = visualizer.draw(
            frame=frame,
            detections=detections,
            classified=classified,
            seg_result=cached_seg_result,
            depth_result=cached_depth_result,
            nav_command=nav_command,
            left_bound=left_bound,
            right_bound=right_bound,
            fps_text=fps.get_summary(),
        )

        # EXIT button
        cv2.rectangle(display, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), (0, 0, 200), -1)
        cv2.putText(display, "EXIT", (BTN_X1 + 15, BTN_Y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if not args.headless:
            cv2.imshow(CFG.WINDOW_NAME, display)

            # ---- Exit conditions ----
            if should_exit or (cv2.waitKey(1) & 0xFF == ord('q')):
                break
            if cv2.getWindowProperty(CFG.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        if args.max_frames > 0 and frame_count >= args.max_frames:
            print(f"[INFO] Reached max_frames={args.max_frames} | {fps.get_summary()}")
            print(f"[INFO] Last NavCommand: {nav_command.action.value} ({nav_command.confidence:.0%}) - {nav_command.reason}")
            break

    # ---- Cleanup ----
    print("\n[SHUTDOWN] Releasing resources...")
    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print("[DONE] Pipeline stopped.")


if __name__ == "__main__":
    main()
