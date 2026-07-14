import cv2
import os

from src.analytics.surge_detector import SurgeDetector
from src.analytics.opposing_flow_detector import OpposingFlowDetector
from src.analytics.turbulence_detector import TurbulenceDetector
from src.analytics.bottleneck_detector import BottleneckDetector
from src.analytics.density_detector import DensityDetector
from src.fall_detection.fall_detector import FallDetector


class RiskEngine:

    def __init__(self):

        self.surge_detector = SurgeDetector()

        self.opposing_detector = OpposingFlowDetector()

        self.turbulence_detector = TurbulenceDetector()

        self.bottleneck_detector = BottleneckDetector()

        self.density_detector = DensityDetector()

        self.fall_detector = FallDetector()

        # For temporal smoothing
        self.previous_scores = {
            i: 0 for i in range(1, 9)
        }

    def assess_risk(self, prev_frame, curr_frame):

        zone_scores = {
            i: {
                "score": 0,
                "reasons": []
            }
            for i in range(1, 9)
        }

        # ==========================
        # Density
        # ==========================

        density_results = (
            self.density_detector.detect_density(
                curr_frame
            )
        )

        for zone in density_results:

            zone_id = zone["zone_id"]

            level = zone["density_level"]

            if level == "HIGH":

                zone_scores[zone_id]["score"] += 30

            elif level == "MODERATE":

                zone_scores[zone_id]["score"] += 15

            if level != "LOW":

                zone_scores[zone_id]["reasons"].append(
                    f"{level} Density"
                )

        # ==========================
        # Surge
        # ==========================

        _, surge_results = (
            self.surge_detector.detect_surge(
                prev_frame,
                curr_frame
            )
        )

        for zone in surge_results:

            zone_id = zone["zone_id"]

            level = zone["surge_level"]

            if level == "SEVERE":

                zone_scores[zone_id]["score"] += 30

            elif level == "MODERATE":

                zone_scores[zone_id]["score"] += 20

            elif level == "MILD":

                zone_scores[zone_id]["score"] += 15

            if level != "NONE":

                zone_scores[zone_id]["reasons"].append(
                    f"{level} Surge"
                )

        # ==========================
        # Opposing Flow
        # ==========================

        opposing = (
            self.opposing_detector.detect_opposing_flow(
                prev_frame,
                curr_frame
            )
        )

        for pair in opposing:

            for zone_id in [
                pair["zone_1"],
                pair["zone_2"]
            ]:

                zone_scores[zone_id]["score"] += 35

                zone_scores[zone_id]["reasons"].append(
                    "Opposing Flow"
                )

        # ==========================
        # Turbulence
        # ==========================

        turbulence = (
            self.turbulence_detector.detect_turbulence(
                prev_frame,
                curr_frame
            )
        )

        for zone in turbulence:

            zone_id = zone["zone_id"]

            level = zone["turbulence_level"]

            if level == "HIGH":

                zone_scores[zone_id]["score"] += 10

                zone_scores[zone_id]["reasons"].append(
                    "High Turbulence"
                )

            elif level == "MODERATE":

                zone_scores[zone_id]["score"] += 5

                zone_scores[zone_id]["reasons"].append(
                    "Moderate Turbulence"
                )

        # ==========================
        # Bottleneck
        # ==========================

        bottlenecks = (
            self.bottleneck_detector.detect_bottlenecks(
                prev_frame,
                curr_frame
            )
        )

        for zone in bottlenecks:

            zone_id = zone["zone_id"]

            level = zone["level"]

            if level == "HIGH":

                zone_scores[zone_id]["score"] += 35

            elif level == "MODERATE":

                zone_scores[zone_id]["score"] += 20

            zone_scores[zone_id]["reasons"].append(
                f"{level} Bottleneck"
            )

        # ==========================
        # Falls
        # ==========================

        falls = self.fall_detector.detect_falls(
            curr_frame
        )

        for fall in falls:

            zone_id = fall["zone_id"]

            if zone_id is None:
                continue

            zone_scores[zone_id]["score"] += 50

            zone_scores[zone_id]["reasons"].append(
                "Fall Detected"
            )

        # ==========================
        # Final Risk
        # ==========================

        final_results = []

        for zone_id in range(1, 9):

            current_score = (
                zone_scores[zone_id]["score"]
            )

            # Temporal smoothing
            previous = self.previous_scores[zone_id]
            if previous == 0:
                score = current_score
            else:
                score = (
                 0.4 * previous
                 + 0.6 * current_score
                )
            self.previous_scores[zone_id] = score

            score = round(score)

            probability = min(
             round(score, 1),
             100
            )

            if score >= 80:

                risk = "CRITICAL"

            elif score >= 55:

                risk = "HIGH"

            elif score >= 30:

                risk = "MODERATE"

            else:

                risk = "LOW"

            final_results.append({

                "zone_id":
                    zone_id,

                "score":
                    score,

                "probability":
                    probability,

                "risk":
                    risk,

                "reasons":
                    list(
                        set(
                            zone_scores[
                                zone_id
                            ]["reasons"]
                        )
                    )
            })

        return final_results


if __name__ == "__main__":

    path = os.path.join(
        "motion_frames",
        "safe"
    )

    images = sorted(
        os.listdir(path)
    )

    prev_frame = cv2.imread(
        os.path.join(path, images[0])
    )

    curr_frame = cv2.imread(
        os.path.join(path, images[1])
    )

    engine = RiskEngine()

    results = engine.assess_risk(
        prev_frame,
        curr_frame
    )

    print("\nFINAL RISK ASSESSMENT:\n")

    for zone in results:

        print(
            f"Zone {zone['zone_id']}: "
            f"{zone['risk']} "
            f"({zone['probability']}%)"
        )

        if zone["reasons"]:

            print(
                "Reasons:",
                ", ".join(
                    zone["reasons"]
                )
            )

        print()