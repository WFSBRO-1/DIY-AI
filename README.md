# NeuroChat AI 0.1 — Android

Offline-first native Android prototype. No local web server, browser, or remote inference service is required.

## Prototype scope
- Native Kotlin Android app.
- A tiny trainable character-level neural model with a learned weight matrix, softmax and SGD.
- Training and text generation run on-device.
- Model weights persist in app-private storage.
- GitHub Actions builds a debug APK.

This is an educational MVP, **not** a Transformer or a ChatGPT-class language model. Its language ability is very limited; it validates a real local weight-training pipeline.

## Build
Run the **Android APK** workflow in GitHub Actions. It uploads `app-debug.apk` as an artifact.
Local build requirements: JDK 17 and Android SDK Platform 35.

## Offline
After installation, creating, training, chatting and saving models work offline. The build workflow downloads dependencies, but the installed app does not depend on a server. Cloud sync, accounts and community are not included in this offline MVP.
