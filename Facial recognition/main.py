import cv2
import numpy as np
import face_recognition
import os

path = 'images'
images = []
classNames = [] 
personsList = os.listdir(path)


for cl in personsList:
    if cl.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        curPerson = cv2.imread(f'{path}/{cl}')
        if curPerson is not None:
            images.append(curPerson)
            classNames.append(os.path.splitext(cl)[0])
        else:
            print(f"Warning: Could not load image {cl}")
    else:
        print(f"Warning: Skipping non-image file {cl}")

print("Loaded classes:", classNames)

def findEncodings(images_list):
    encodeList = []
    for img in images_list:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        face_encodings = face_recognition.face_encodings(img_rgb)
        
        if len(face_encodings) > 0:
            encode = face_encodings[0]
            encodeList.append(encode)
        else:
            print("Warning: No face found in an image")
            encodeList.append(None)
    
    return encodeList

encodeListKnown = findEncodings(images)
print('Encoding Complete.')

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

while True:
    success, img = cap.read()
    
    if not success:
        print("Error: Could not read frame from camera")
        break 

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)


    faceCurrentFrame = face_recognition.face_locations(imgS)
    encodeCurrentFrame = face_recognition.face_encodings(imgS, faceCurrentFrame)

    for encodeFace, faceLoc in zip(encodeCurrentFrame, faceCurrentFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace) 

        valid_distances = [d for d in faceDis if d is not None] 
        
        if len(valid_distances) > 0: 
            matchIndex = np.argmin(valid_distances) 
            
            if matches[matchIndex]:
                name = classNames[matchIndex].upper() 
                print(name)
                
                y1, x2, y2, x1 = faceLoc  
                y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4 
                
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            else:
                print("Unknown person")
        else:
            print("No valid encodings found")

    cv2.imshow('Face Recognition', img)

    

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()