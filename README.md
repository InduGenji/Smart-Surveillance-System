#Smart Surveillance System:
   A real-time face recognition and alert system built using Python and OpenCV that identifies known individuals and detects unknown faces using a webcam.

#Features

- Real-time face detection and recognition
- Identifies known faces from a dataset
- Detects unknown faces and triggers an alert sound
- Captures and stores images of unknown individuals
- Live video feed with labeled face bounding boxes

#Technologies Used

- Python
- OpenCV
- face_recognition
- NumPy
- playsound
- Threading

#How to Run the Project

1. Clone the repository:
git clone https://github.com/InduGenji/Smart-Surveillance-System.git

2.Navigate to the project folder:
cd Smart-Surveillance-System

3.Install required libraries:
pip install opencv-python face_recognition numpy playsound
Add known face images inside the dataset folder
(each person should have a separate folder)

4.Run the program:
python smart_surveillance.py
Press Q to stop the camera.

#Output:

Green box → Known face

Red box → Unknown face

Alert sound plays for unknown faces

Image of unknown person is saved automatically

#Author

Indu Genji
GitHub: https://github.com/InduGenji


