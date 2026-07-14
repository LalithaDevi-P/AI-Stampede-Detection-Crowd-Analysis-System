import cv2
import os

from src.analytics.zone_manager import ZoneManager
from src.risk.risk_engine import RiskEngine


class RealTimePipeline:

    def __init__(self, video_source):

        self.video_source = video_source

        self.zone_manager = ZoneManager()

        self.risk_engine = RiskEngine()

    def get_color(self, risk):

        if risk == "CRITICAL":
            return (0, 0, 255)      # Red

        elif risk == "HIGH":
            return (0, 165, 255)    # Orange

        elif risk == "MODERATE":
            return (0, 255, 255)    # Yellow

        return (0, 255, 0)          # Green

    def run(self):

        cap = cv2.VideoCapture(self.video_source)

        if not cap.isOpened():
            print("Cannot open video.")
            return

        os.makedirs("output", exist_ok=True)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps == 0:
            fps = 25

        output_path = os.path.join(
            "output",
            "processed_output.mp4"
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        ret, prev_frame = cap.read()

        if not ret:
            print("Cannot read video.")
            cap.release()
            return

        frame_count = 0

        while True:

            ret, curr_frame = cap.read()

            if not ret:
                break

            frame_count += 1

            results = self.risk_engine.assess_risk(
                prev_frame,
                curr_frame
            )

            zones = self.zone_manager.get_zones(
                curr_frame
            )

            for zone in zones:

                zone_id = zone["zone_id"]

                result = next(
                    r for r in results
                    if r["zone_id"] == zone_id
                )

                risk = result["risk"]
                probability = result["probability"]

                color = self.get_color(risk)

                x1 = zone["x1"]
                y1 = zone["y1"]
                x2 = zone["x2"]
                y2 = zone["y2"]

                cv2.rectangle(
                    curr_frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    curr_frame,
                    f"Z{zone_id}: {risk}",
                    (x1 + 5, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                cv2.putText(
                    curr_frame,
                    f"{probability:.0f}%",
                    (x1 + 5, y1 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                reasons = ", ".join(
                    result["reasons"][:2]
                )

                if reasons:

                    cv2.putText(
                        curr_frame,
                        reasons,
                        (x1 + 5, y1 + 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1
                    )

            cv2.putText(
                curr_frame,
                f"Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            writer.write(curr_frame)

            cv2.imshow(
                "Stampede Prediction System",
                curr_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            prev_frame = curr_frame.copy()

        cap.release()

        writer.release()

        cv2.destroyAllWindows()

        print("\nProcessed video saved at:")
        print(output_path)


if __name__ == "__main__":

    video_path = input(
        "Enter video path: "
    ).strip()

    pipeline = RealTimePipeline(
        video_source=video_path
    )

    pipeline.run()