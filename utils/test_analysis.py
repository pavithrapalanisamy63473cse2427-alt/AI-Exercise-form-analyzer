import json
from form_analysis import calculate_angle, calculate_score, get_correction

path = "/home/ubuntu/AI-Exercise-form-analyzer/poses/6454280-uhd_2160_3840_24fps_pose.json"

with open(path) as f:
    data = json.load(f)

for frame in data["frames"]:
    if frame["detected"]:
        landmarks = frame["landmarks"]

        points = {}
        for lm in landmarks:
            points[lm["name"]] = [lm["x"], lm["y"]]

        knee = calculate_angle(
            points["LEFT_HIP"],
            points["LEFT_KNEE"],
            points["LEFT_ANKLE"]
        )

        print("Knee Angle:", knee)
        print("Score:", calculate_score(0))
        print("Suggestion:",get_correction(knee))
        break
hip = calculate_angle(
    points["LEFT_SHOULDER"],
    points["LEFT_HIP"],
    points["LEFT_KNEE"]
)

elbow = calculate_angle(
    points["LEFT_SHOULDER"],
    points["LEFT_ELBOW"],
    points["LEFT_WRIST"]
)

print("Hip Angle:", hip)
print("Elbow Angle:", elbow)
