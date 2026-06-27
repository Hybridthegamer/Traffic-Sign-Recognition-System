"""
predict.py
----------
Run inference on a single image or video file.

Usage:
  # Single image
  python predict.py --input path/to/sign.jpg --model models/best_model.h5

  # Video file
  python predict.py --input path/to/video.mp4 --model models/best_model.h5 --video

  # Webcam (source=0)
  python predict.py --webcam --model models/best_model.h5
"""

import argparse
import sys
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(description='Traffic Sign Recognition — Inference')
    p.add_argument('--model', type=str, default='models/best_model.h5',
                   help='Path to trained .h5 model')
    p.add_argument('--input', type=str, default=None,
                   help='Path to image or video file')
    p.add_argument('--video',  action='store_true', help='Treat --input as video')
    p.add_argument('--webcam', action='store_true', help='Use live webcam (source 0)')
    p.add_argument('--output', type=str, default=None,
                   help='Save annotated video to this path')
    p.add_argument('--no_display', action='store_true',
                   help='Suppress OpenCV window (headless mode)')
    return p.parse_args()


def main():
    args = parse_args()

    from src.model.cnn_model import load_trained_model
    from src.fuzzy.fuzzy_classifier import FuzzyTrafficSignClassifier, TrafficSignRecognizer
    from src.utils.data_loader import load_single_image, CLASS_NAMES

    print(f"Loading model from: {args.model}")
    model = load_trained_model(args.model)
    fuzzy = FuzzyTrafficSignClassifier()
    recognizer = TrafficSignRecognizer(model, fuzzy)

    if args.webcam or args.video:
        from src.utils.realtime_recognition import run_realtime_recognition
        source = 0 if args.webcam else args.input
        run_realtime_recognition(
            recognizer,
            source=source,
            output_path=args.output,
            display=not args.no_display,
        )

    elif args.input:
        import cv2
        img_path = args.input
        original = cv2.imread(img_path)
        if original is None:
            print(f"Error: could not read image {img_path}")
            sys.exit(1)

        preprocessed = load_single_image(img_path)
        result = recognizer.predict(preprocessed, original)

        print("\n" + "="*55)
        print(f"  Image         : {img_path}")
        print(f"  Predicted Sign: {result['class_name']}")
        print(f"  CNN Confidence: {result['cnn_confidence']:.2%}")
        print(f"  Fuzzy Refined : {result['refined_confidence']:.2%}")
        print(f"  Certainty     : {result['certainty_label']}")
        print(f"  Image Quality : {result['image_quality']:.2%}")
        print("  Top-5 Predictions:")
        for i, pred in enumerate(result['top5_predictions']):
            print(f"    {i+1}. {pred['class_name']:<42} {pred['probability']:.2%}")
        print("="*55)

        # Optionally display the image
        if not args.no_display:
            from src.utils.realtime_recognition import draw_prediction_overlay
            annotated = draw_prediction_overlay(original.copy(), result)
            cv2.imshow('Traffic Sign Recognition', annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        if args.output:
            import cv2 as _cv2
            from src.utils.realtime_recognition import draw_prediction_overlay as _draw
            annotated = _draw(original.copy(), result)
            _cv2.imwrite(args.output, annotated)
            print(f"Annotated image saved to: {args.output}")
    else:
        print("Specify --input <path>, --video, or --webcam")
        sys.exit(1)


if __name__ == '__main__':
    main()
