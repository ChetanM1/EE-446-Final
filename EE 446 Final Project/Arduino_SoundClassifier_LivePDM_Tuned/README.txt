EE446 TinyML Sound Classifier - LIVE PDM TUNED Version

This version is meant to reduce the model being overly biased toward background.

Files:
  SoundClassifierLivePDM_Tuned.ino
  model_settings.h
  sound_model.h.placeholder

How to use:
1. Copy your notebook-generated sound_model.h into this folder.
2. Open SoundClassifierLivePDM_Tuned.ino in Arduino IDE.
3. Select Arduino Nano 33 BLE.
4. Upload.
5. Open Serial Monitor at 115200 baud.

What changed:
- Live PDM microphone input.
- Background logit penalty.
- Footstep/vehicle logit boost.
- Smoothing.
- RMS/peak debug output.
- Energy gate for quiet audio.

Recommended tuning:
- If it still predicts background too much:
    kBackgroundLogitBias = -1.50
    kFootstepLogitBias   =  0.80
    kVehicleLogitBias    =  0.80
    kNonBackgroundMargin =  0.25

- If it false-alerts too much:
    kBackgroundLogitBias = -0.70
    kFootstepLogitBias   =  0.30
    kVehicleLogitBias    =  0.30
    kNonBackgroundMargin =  0.10

- If it misses quieter sounds:
    lower kMinRmsForAlert or increase kPdmGain.

Important:
This is still not a perfect librosa MFCC implementation. It is an embedded live-audio approximation
plus calibration. The most correct long-term fix is to retrain the model using the same embedded
feature extraction used in the Arduino sketch, or implement true MFCC/audio frontend on Arduino.
