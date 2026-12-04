<p align="center">
  <img src="docs/images/hero.png" alt="Drone detect: detect drones on camera and steer a pan tilt mount" width="100%">
</p>

<p align="center">
  <img alt="model" src="https://img.shields.io/badge/model-YOLO-222222?style=flat-square">
  <img alt="tracking" src="https://img.shields.io/badge/tracking-pan%20tilt%20servos-222222?style=flat-square">
  <img alt="alerts" src="https://img.shields.io/badge/alerts-LINE-222222?style=flat-square">
  <img alt="modes" src="https://img.shields.io/badge/modes-day%20%2F%20night-222222?style=flat-square">
</p>

<p align="center">
  <b>Detect drones and aircraft on a live camera, follow them with a pan tilt mount, and send an alert with a photo.</b><br>
  Python, YOLO, OpenCV, an Arduino servo controller and the LINE Messaging API.
</p>

---

## Why this exists

Small drones are hard to see and hard to follow by eye, especially at dusk. A camera with a detector can watch continuously, and a pan tilt mount can keep the target in the frame so a person sees what the system sees.

## How it works

![Camera into YOLO, threat level, then LINE alert and servo tracking. Diagram by the author.](docs/images/flow.png)

1. **See.** A camera feeds frames to a YOLO model trained on drone, aircraft, helicopter and UAV classes.
2. **Classify.** Each detection gets a threat level from its class and confidence. Frames with detections are saved with a JSON record.
3. **Follow.** The target's position is sent as JSON over serial to an Arduino, which moves two servos with smoothing.
4. **Alert.** A LINE message with time, confidence, threat level and a photo is sent when confidence is above 80%, the target has been seen three times in a row, and at least 5 seconds have passed since the last alert.
5. **Night mode.** When frame brightness falls below 50, the system switches to a light based detection mode.

## Features

- Command line options for model, confidence, camera and log level.
- Keyboard controls: save frame, reset statistics, pause, night mode, full screen.
- Logs, saved detections and reports in separate folders.

<p align="center">
  <img src="image/ex1.JPG" alt="Detection example" width="70%">
</p>

## Quickstart

```bash
pip install opencv-python torch ultralytics line-bot-sdk
export LINE_CHANNEL_SECRET=...  LINE_CHANNEL_ACCESS_TOKEN=...  LINE_USER_ID=...
python main.py --model best.pt --confidence 0.5 --camera 0
```
Upload `arduino_code/arduino/arduino.ino` to the servo controller and connect it over USB.

## Repository layout

```
main.py                 entry point and command line
system.py               detection loop, threat levels, saving, alerts
night_detection.py      low light mode
servo_control.py        serial link to the pan tilt Arduino
line_notification.py    LINE Messaging API
arduino_code/           servo firmware
best.pt                 trained detector
image/                  diagram, example, demo video
```

## Limitations and next steps

- Detection confidence is not distance. A small nearby drone and a large far aircraft can look the same.
- Night mode looks for lights, so it will also react to stars, aircraft lights and street lamps.
- `__pycache__/` should be removed from the repository.

## Credits

Built by Teerathap Yaisungnoen with a friend, as a real time drone tracking prototype.

## License

No license file yet. All rights reserved until one is added.
