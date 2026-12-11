import cv2, os, argparse, random

def init_parameter():
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument("--videos", type=str, default='foo_videos/', help="Dataset folder")
    parser.add_argument("--results", type=str, default='foo_results/', help="Results folder")
    args = parser.parse_args()
    return args

args = init_parameter()
os.makedirs(args.results, exist_ok=True)

########################################################
# Here you should initialize your method
# ------------------------------------------------------

########################################################

for video_name in sorted(os.listdir(args.videos)):
    name, ext = os.path.splitext(video_name)  
    if ext.lower() != ".mp4":
        continue
    
    onset = None

    # Open the video file and read it frame by frame
    cap = cv2.VideoCapture(os.path.join(args.videos, video_name))
    while True:
        ret, img = cap.read()
        if not ret:
            break
        ########################################################
        # Here you should add your code for applying your method
        # ------------------------------------------------------

        ########################################################
    cap.release()

    # Write the results to a text file
    out = os.path.join(args.results, name + ".txt")
    with open(out, "w") as f:
        if onset is not None:
            f.write(str(onset))