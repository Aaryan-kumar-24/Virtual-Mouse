import cv2
import mediapipe as mp
import math


class handDetector:

    def __init__(
        self,
        mode=False,
        maxHands=1,
        detectionCon=0.4,
        trackCon=0.4
    ):

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=mode,
            max_num_hands=maxHands,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon
        )

        self.tipIds = [4, 8, 12, 16, 20]

    def findHands(self, img):

        imgRGB = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        self.results = self.hands.process(imgRGB)

        return img

    def findPosition(self, img, handNo=0):

        self.lmList = []
        bbox = []

        if self.results.multi_hand_landmarks:

            myHand = self.results.multi_hand_landmarks[handNo]

            xList = []
            yList = []

            for id, lm in enumerate(myHand.landmark):

                h, w, c = img.shape

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                xList.append(cx)
                yList.append(cy)

                self.lmList.append(
                    [id, cx, cy]
                )

            bbox = (
                min(xList),
                min(yList),
                max(xList),
                max(yList)
            )

        return self.lmList, bbox

    def fingersUp(self):

        if len(self.lmList) == 0:
            return [0, 0, 0, 0, 0]

        fingers = []

        # Thumb
        if abs(
            self.lmList[4][1] -
            self.lmList[2][1]
        ) > 30:

            fingers.append(1)

        else:

            fingers.append(0)

        # Index, Middle, Ring, Pinky
        for id in range(1, 5):

            if self.lmList[
                self.tipIds[id]
            ][2] < self.lmList[
                self.tipIds[id] - 2
            ][2]:

                fingers.append(1)

            else:

                fingers.append(0)

        return fingers

    def findDistance(self, p1, p2):

        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]

        return math.hypot(
            x2 - x1,
            y2 - y1
        )