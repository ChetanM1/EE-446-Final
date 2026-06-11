#ifndef MODEL_SETTINGS_H
#define MODEL_SETTINGS_H

// Classes must match notebook label order.
// Your notebook label order has been:
//   0 = background
//   1 = footstep
//   2 = vehicle
const int kNumClasses = 3;

const char* const kClassNames[kNumClasses] = {
  "background",
  "footstep",
  "vehicle"
};

// Audio capture settings.
// Keep this at 1 second. Setting it to 3 seconds caused RAM overflow.
const int kAudioSampleRate = 16000;
const int kClipSeconds = 1;
const int kAudioSampleCount = kAudioSampleRate * kClipSeconds;

// Model/input settings based on notebook feature dimensions.
// Do not change these unless you retrain the model.
const int kNumMfcc = 40;
const int kExpectedTimeFrames = 32;
const int kExpectedChannels = 1;

const int kFeatureElementCount =
    kNumMfcc *
    kExpectedTimeFrames *
    kExpectedChannels;

// Embedded feature approximation settings
const int kFrameLength = 512;
const int kMaxFeatureElements = 2048;

// Tensor arena for TFLite Micro.
// If AllocateTensors fails, increase this.
// If linker/RAM overflow happens, decrease this.
const int kTensorArenaSize = 120 * 1024;

// Microphone gain.
// Raise if vehicle/footstep sounds are weak.
// Lower if the audio clips or outputs become unstable.
const int kPdmGain = 50;

// Alert threshold for printing ALERT lines.
// Lower = easier to trigger footstep/vehicle alert.
const float kAlertThreshold = 0.55f;

// Delay after each inference before restarting microphone
const int kPostInferenceDelayMs = 100;

// Quiet audio gate.
// If Audio RMS is below this, force background.
// Lower this if vehicles are quiet and not triggering.
// Raise it if quiet room noise causes false alerts.
const float kMinRmsForAlert = 70.0f;

// Class calibration.
// Negative background bias makes the model less stuck on background.
// Footstep is reduced now because it already detects footsteps.
// Vehicle is boosted more because it is currently weaker.
const float kBackgroundLogitBias = -1.40f;
const float kFootstepLogitBias   =  0.65f;
const float kVehicleLogitBias    =  1.40f;

// Allows footstep/vehicle to beat background when they are close.
// Higher = easier for non-background classes to win.
const float kNonBackgroundMargin = 0.25f;

// Minimum smoothed probability needed before footstep/vehicle can beat
// background by the margin.
const float kNonBackgroundMinConfidence = 0.20f;

// Probability smoothing.
// 1.0 = only current 1-second window, fast but jittery.
// 0.35 = remembers previous windows, similar to a multi-second decision window.
const float kSmoothingAlpha = 0.35f;

#endif