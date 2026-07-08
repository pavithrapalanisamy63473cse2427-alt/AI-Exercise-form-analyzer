import numpy as np

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return round(angle, 2)


def calculate_score(mistakes):
    return max(0, 100 - mistakes * 5)
def calculate_knee_angle(hip, knee, ankle):
    return calculate_angle(hip, knee, ankle)

def calculate_hip_angle(shoulder, hip, knee):
    return calculate_angle(shoulder, hip, knee)


def calculate_elbow_angle(shoulder, elbow, wrist):
    return calculate_angle(shoulder, elbow, wrist)


def detect_mistakes(knee_angle, hip_angle, elbow_angle):
    mistakes = []

    if knee_angle < 70:
        mistakes.append("Keep knees aligned")

    if hip_angle < 50:
        mistakes.append("Maintain proper hip position")

    if elbow_angle > 160:
        mistakes.append("Bend elbows properly")

    return mistakes


def calculate_reps(angle_list):
    return len([a for a in angle_list if a < 90])
def get_correction(angle):
    if angle < 90:
        return "Good form"
    else:
        return "Maintain proper posture"
