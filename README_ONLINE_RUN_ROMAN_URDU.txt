SMART ATTENDANCE SYSTEM - ONLINE RUN CODE

Roman Urdu Short Guide:

1) Ye online version Streamlit ke browser camera se chale ga.
2) Normal cv2.VideoCapture(0) online cloud par use nahi karna, kyun ke wo server/laptop camera issue de sakta hai.
3) Is online app mein st.camera_input use kiya gaya hai, is liye user apne browser se photo capture kare ga.
4) Pehle Student Registration page par student ka name, roll number aur 10–15 photos save karein.
5) Har student ki photos data/student_images/roll_no folder mein save hongi.
6) Build / Rebuild Face Encodings button press karein. Is se encodings.pkl file banegi.
7) Attendance Mark page par student photo capture karein aur Mark Attendance press karein.
8) Agar face match ho gaya to attendance data/attendance_log.csv mein save ho jayegi.
9) Same student ki same date par duplicate attendance save nahi hogi.
10) Attendance Report section se percentage calculate aur CSV download ho sakti hai.

Online Deploy Steps:

A) GitHub par new repository banayen.
B) Is folder ke files upload karein:
   - app_online.py
   - requirements.txt
   - packages.txt
   - .streamlit/config.toml

C) Streamlit Community Cloud open karein.
D) New app create karein.
E) Repository select karein.
F) Main file path mein app_online.py likhein.
G) Deploy press karein.
H) Browser camera permission Allow karein.

Local Run Steps:

1) Folder open karein.
2) Terminal/cmd mein command run karein:
   pip install -r requirements.txt

3) App run karein:
   streamlit run app_online.py

Important:
- Face recognition library build mein time lag sakta hai.
- Agar online deploy par dlib/face_recognition install issue aaye to Python 3.10/3.11 compatible environment use karein ya Render/Railway par deploy karein.
- Viva se pehle apna aur friend ka data zaroor register kar lein.
