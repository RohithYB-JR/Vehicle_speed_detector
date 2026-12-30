import cv2
from config import settings
out=settings.PROJECT_DIR/"motorcycle_training_staging"/"images"
out.mkdir(parents=True,exist_ok=True)
interval=2.0
saved=0
for video in settings.RAW_VIDEO_DIR.iterdir():
    if video.suffix.lower() not in {".mp4",".mov",".avi",".mkv"}: continue
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:
        cap.release(); continue
    step=max(1,int(fps*interval)); n=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        if n%step==0:
            cv2.imwrite(str(out/f"{video.stem}_{n:08d}.jpg"),frame); saved+=1
        n+=1
    cap.release()
print("Extracted frames:",saved,"to",out)
print("Manually annotate ALL visible vehicles, including motorcycles and non-motorcycles.")
