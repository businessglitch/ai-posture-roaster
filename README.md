# AI Posture Roaster

An AI-powered posture monitor that watches you through your webcam and verbally destroys you every time you slouch. Uses MediaPipe Pose detection to track your spine, shoulders, and head in real-time -- then roasts you out loud with savage text-to-speech insults.

Your posture will improve. Your self-esteem might not.

## Demo

[![Watch the video](https://img.shields.io/badge/YouTube-Watch%20Demo-red?style=for-the-badge&logo=youtube)](https://youtube.com/YOUR_VIDEO_LINK_HERE)

## What It Detects

- **Slouching** -- head dropping relative to your shoulders
- **Forward lean** -- leaning too close to the screen
- **Uneven shoulders** -- one shoulder higher than the other
- **Head tilt** -- head tilting to one side

## Sample Roasts

> "Oh look, the human shrimp is back. Sit up, you absolute walnut."

> "Your spine called. It wants a divorce."

> "You look like a melting candle. Fix your posture, you donkey."

> "Are you trying to eat the monitor? Lean back, you absolute goon."

## Setup

```bash
git clone https://github.com/businessglitch/ai-posture-roaster.git
cd ai-posture-roaster
pip install -r requirements.txt
python posture_monitor.py
```

## How To Use

1. Run the app -- your webcam feed opens with a pose skeleton overlay
2. Sit up straight and press **C** to calibrate your good posture
3. Start working -- the app monitors you in the background
4. Slouch and get roasted. Fix your posture and the roasting stops
5. Press **Q** to quit

## Tech Stack

- **Python**
- **OpenCV** -- webcam capture and display
- **MediaPipe Pose** -- real-time body landmark detection
- **pyttsx3** -- text-to-speech for the roasts
- **NumPy** -- vector math for posture calculations

## Requirements

- Python 3.8+
- Webcam
- Windows (uses `pyttsx3` with Windows SAPI voices)

## Connect

- Instagram: [@byte.mov](https://instagram.com/byte.mov)
- YouTube: [Watch the full video](https://youtube.com/YOUR_VIDEO_LINK_HERE)

## License

MIT
