---
title: Multi Hazard Prediction App
emoji: 🌍
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Multi-Hazard Prediction App

This application predicts various environmental hazards including Floods, Droughts, and Earthquakes using machine learning models.

## Features
- **Flood Prediction**: Using XGBoost model
- **Drought Prediction**: Based on soil and climate data
- **Earthquake Prediction**: Real-time analysis of seismic patterns
- **User Authentication**: Secure login and personalized alerts
- **Location-based Alerts**: SMS notifications via Twilio

## Deployment on Hugging Face Spaces
This app is configured to run as a Docker container on Hugging Face Spaces.

### Setup Instructions
1. Create a new Space on Hugging Face.
2. Select **Docker** as the SDK.
3. Upload all files from this project.
4. Set the following Environment Variables (Secrets) in the Space settings if you want the full functionality:
   - `SECRET_KEY`: A long random string for session security.
   - `LOCATIONIQ_KEY`: Your LocationIQ API key for location searching.
   - `TWILIO_ACCOUNT_SID`: Your Twilio SID.
   - `TWILIO_AUTH_TOKEN`: Your Twilio Auth Token.
   - `TWILIO_FROM_NUMBER`: Your Twilio phone number.
   - `GLOBAL_ALERT_MESSAGE`: (Optional) A message to show to all users.
