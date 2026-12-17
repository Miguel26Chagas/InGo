import cv2
import math
from insightface.app import PersonAnalysis


analysis_fps = 2
auto_update = True

image = cv2.imread("images/mgl.jpg")
video = cv2.VideoCapture('images/my_video.mp4')

try:
    if not video.isOpened():
        raise OSError("images/my_video.mp4")
    source_fps = video.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("CAP_PROP_FPS")
    frame_step = max(1, math.ceil(source_fps / analysis_fps))

    with PersonAnalysis(name="cheetah_s") as app:
        registration = app.register("miguel_001", "images/reference.jpg")
        if registration.accepted == 0:
            raise ValueError(registration.rejected)

        if image is not None: # If you want to test with a single image, you can use this block
            observations = app.get(image)
            matches = app.match(observations)
            for result in matches:
                print(f"person_id: {result.person_id}, person_id:{result.person_id},similarity: {result.similarity}")

        frame_index = -1
        while True:
            ok, frame = video.read()
            if not ok:
                if frame_index < 0:
                    raise OSError("images/my_video.mp4")
                break
            frame_index += 1
            if frame_index % frame_step:
                continue
            matches = app.match(app.get(frame))
            if auto_update:
                app.update(matches)
            for result in matches:
                print(frame_index / source_fps, result.to_dict())
finally:
        video.release()


print(PersonAnalysis.__name__)