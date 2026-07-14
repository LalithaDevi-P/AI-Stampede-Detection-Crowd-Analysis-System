import cv2

class ZoneManager:
    def __init__(self, rows=2, cols=4):
        # Configured for your exact 2x4 grid layout (8 Micro-Zones total)
        self.rows = rows
        self.cols = cols

    def get_zones(self, frame):
        height, width = frame.shape[:2]

        zone_width = width // self.cols
        zone_height = height // self.rows

        zones = []
        zone_id = 1

        for row in range(self.rows):
            for col in range(self.cols):
                x1 = col * zone_width
                y1 = row * zone_height
                x2 = x1 + zone_width
                y2 = y1 + zone_height

                zones.append({
                    "zone_id": zone_id,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
                zone_id += 1

        return zones

    def draw_zones(self, frame):
        zones = self.get_zones(frame)

        for zone in zones:
            # Draw a clean blue boundary line for each micro-zone
            cv2.rectangle(
                frame,
                (zone["x1"], zone["y1"]),
                (zone["x2"], zone["y2"]),
                (255, 0, 0),
                2
            )

            # Overlay the Zone ID text label (Z1 through Z8)
            cv2.putText(
                frame,
                f'Z{zone["zone_id"]}',
                (zone["x1"] + 10, zone["y1"] + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        return frame

if __name__ == "__main__":
    print("[*] Zone Manager Engine Calibrated and Loaded Successfully (8-Zone Mode).")