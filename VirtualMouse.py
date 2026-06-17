import cv2
import numpy as np
import HandTrackingModule as htm
import time
from pynput.mouse import Controller, Button

# Camera Resolution
wCam, hCam = 640, 480

# Smaller frame reduction = faster movement
frameR = 40

cap = cv2.VideoCapture(0)

cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(maxHands=1)

mouse = Controller()

pTime = 0

while True:

    success, img = cap.read()

    if not success:
        continue

    img = cv2.flip(img, 1)

    img = detector.findHands(img)

    lmList, bbox = detector.findPosition(img)

    if len(lmList) != 0:

        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]

        fingers = detector.fingersUp()

        cv2.rectangle(
            img,
            (frameR, frameR),
            (wCam - frameR, hCam - frameR),
            (255, 0, 255),
            2
        )

        # Move Mouse
        if fingers[1] == 1 and fingers[2] == 0:

            screen_w = 1728  # Change if needed
            screen_h = 1117  # Change if needed

            x3 = np.interp(
                x1,
                (frameR, wCam - frameR),
                (0, screen_w)
            )

            y3 = np.interp(
                y1,
                (frameR, hCam - frameR),
                (0, screen_h)
            )

            mouse.position = (int(x3), int(y3))

            cv2.circle(
                img,
                (x1, y1),
                15,
                (255, 0, 255),
                cv2.FILLED
            )

        # Click
        if fingers[1] == 1 and fingers[2] == 1:

            length, img, lineInfo = detector.findDistance(
                8,
                12,
                img
            )

            if length < 35:

                cv2.circle(
                    img,
                    (lineInfo[4], lineInfo[5]),
                    15,
                    (0, 255, 0),
                    cv2.FILLED
                )

                mouse.click(Button.left, 1)

                time.sleep(0.15)

    cTime = time.time()

    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(
        img,
        f"FPS: {int(fps)}",
        (20, 50),
        cv2.FONT_HERSHEY_PLAIN,
        3,
        (255, 0, 0),
        3
    )

    cv2.imshow("Virtual Mouse", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()