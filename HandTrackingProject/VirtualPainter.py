import cv2
import numpy as np
import time
import os
import math
import HandTrackingModule as htm


brushThickness = 15
eraserThickness = 50


folderPath = "Header"
myList = os.listdir(folderPath)
print(myList)
overlayList = []
for imPath in myList:
    image = cv2.imread(f'{folderPath}/{imPath}')
    overlayList.append(image)
print(len(overlayList))
header = overlayList[0]
drawColor = (255.0,255)


cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

detector = htm.handDetector(detectionCon=0.85)
xp, yp = 0, 0
imgCanvas = np.zeros((720, 1280, 3),np.uint8)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if len(lmList)!= 0:
        #print(lmList)

        # tip of index, middle fingers
        x1,y1 = lmList[8][1:]#pointing finger
        x2,y2 = lmList[12][1:]#middle finger
        x3,y3 = lmList[4][1:]#thumb
        x4,y4 = lmList[20][1:]#small finger


        fingers = detector.fingersUp()
        #print(fingers)

        #selecttion mode - two fingers
        if fingers[1] and fingers[2]:
            xp, yp = 0, 0
            print("Selection Mode")
            if y1 < 125:
                if 350<x1<450:
                    header = overlayList[0]
                    drawColor = (255, 0, 255)
                elif 550<x1<750:
                    header = overlayList[1]
                    drawColor = (0, 255, 0)
                elif 800<x1<950:
                    header = overlayList[2]
                    drawColor = (255, 165, 0)
                elif 1050<x1<1200:
                    header = overlayList[3]
                    drawColor = (0, 0, 0)
            cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)


        #drawing mode - ppointing finger
        if fingers[1] and fingers[2]==False:
            cv2.circle(img, (x1,y1),15, drawColor, cv2.FILLED)
            print("Drawing Mode")
            if xp==0 and yp==0:
                xp, yp = x1, y1

            if drawColor == (0,0,0):
                cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserThickness)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, eraserThickness)
            else:
                cv2.line(img, (xp,yp),(x1,y1), drawColor, brushThickness)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, brushThickness)
            xp, yp = x1, y1





##changes
        if all(fingers[i] == 0 for i in range(0, 5)):
            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
            xp, yp = [x1, y1]

        ## Adjust the thickness of the line using the index finger and thumb
        selecting = [1, 1, 0, 0, 0]  # Selecting the thickness of the line
        setting = [1, 1, 0, 0, 1]  # Setting the thickness chosen
        if all(fingers[i] == j for i, j in zip(range(0, 5), selecting)) or all(
                fingers[i] == j for i, j in zip(range(0, 5), setting)):

            # Getting the radius of the circle that will represent the thickness of the draw
            # using the distance between the index finger and the thumb.
            r = int(math.sqrt((x1 - x3) ** 2 + (y1 - y3) ** 2) / 3)

            # Getting the middle point between these two fingers
            x0, y0 = [(x1 + x3) / 2, (y1 + y3) / 2]

            # Getting the vector that is orthogonal to the line formed between
            # these two fingers
            v1, v2 = [x1 - x3, y1 - y3]
            v1, v2 = [-v2, v1]

            # Normalizing it
            mod_v = math.sqrt(v1 ** 2 + v2 ** 2)
            v1, v2 = [v1 / mod_v, v2 / mod_v]

            # Draw the circle that represents the draw thickness in (x0, y0) and orthogonaly
            # translated c units
            c = 3 + r
            x0, y0 = [int(x0 - v1 * c), int(y0 - v2 * c)]
            cv2.circle(image, (x0, y0), int(r / 2), drawColor, -1)

            # Setting the thickness chosen when the pinky finger is up
            if fingers[4]:
                thickness = r
                cv2.putText(image, 'Check', (x4 - 25, y4 - 8), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (0, 0, 0), 1)

            xp, yp = [x1, y1]





    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray,50,255,cv2.THRESH_BINARY_INV )
    imgInv = cv2.cvtColor(imgInv,cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img,imgInv)
    img = cv2.bitwise_or(img,imgCanvas)


    img[0:125, 0:1280] = header
    #img = cv2.addWeighted(img, 0.5, imgCanvas, 0.5, 0)
    cv2.imshow("Image", img)
    #cv2.imshow("Canvas", imgCanvas)
    cv2.waitKey(1)