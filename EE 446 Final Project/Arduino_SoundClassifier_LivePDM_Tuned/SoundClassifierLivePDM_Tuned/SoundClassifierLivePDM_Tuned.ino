/*
  EE446 TinyML Sound Classifier - LIVE PDM Microphone, Tuned Serial Version

  Changes compared with the first live version:
  - Uses real PDM microphone audio, not synthetic input.
  - Adds a live audio RMS/peak measurement.
  - Adds background-bias correction so the classifier is less stuck on background.
  - Adds probability smoothing to reduce jitter.
  - Adds an energy gate: very quiet audio is treated as background.
  - Prints raw probabilities, adjusted probabilities, RMS, peak, and inference time.

  Required files in this same folder:
    SoundClassifierLivePDM_Tuned.ino
    model_settings.h
    sound_model.h  <-- copy from notebook output
*/

#include <Arduino.h>
#include <PDM.h>
#include <math.h>

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

#include "model_settings.h"
#include "sound_model.h"

namespace {
const tflite::Model* tfl_model = nullptr;
tflite::AllOpsResolver resolver;

alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

volatile bool audio_ready = false;
volatile int audio_samples_collected = 0;
int16_t audio_buffer[kAudioSampleCount];

float feature_buffer[kMaxFeatureElements];

float smoothed_probs[kNumClasses] = {1.0f, 0.0f, 0.0f};
unsigned long inference_count = 0;

float last_rms = 0.0f;
float last_peak = 0.0f;
}

void OnPDMdata() {
  int bytes_available = PDM.available();

  while (bytes_available > 0 && !audio_ready) {
    int samples_remaining = kAudioSampleCount - audio_samples_collected;
    if (samples_remaining <= 0) {
      audio_ready = true;
      break;
    }

    int max_bytes = samples_remaining * (int)sizeof(int16_t);
    int bytes_to_read = bytes_available;
    if (bytes_to_read > max_bytes) bytes_to_read = max_bytes;

    int bytes_read = PDM.read((char*)&audio_buffer[audio_samples_collected], bytes_to_read);
    if (bytes_read > 0) {
      audio_samples_collected += bytes_read / (int)sizeof(int16_t);
    }

    bytes_available -= bytes_read;

    if (audio_samples_collected >= kAudioSampleCount) {
      audio_ready = true;
      break;
    }
  }
}

int8_t QuantizeFeature(float value) {
  const float scale = input->params.scale;
  const int zero_point = input->params.zero_point;

  int32_t q = (int32_t)roundf(value / scale) + zero_point;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return (int8_t)q;
}

float DequantizeOutput(int class_index) {
  if (output->type == kTfLiteInt8) {
    const int8_t q = output->data.int8[class_index];
    return output->params.scale * ((int)q - output->params.zero_point);
  }

  if (output->type == kTfLiteUInt8) {
    const uint8_t q = output->data.uint8[class_index];
    return output->params.scale * ((int)q - output->params.zero_point);
  }

  return output->data.f[class_index];
}

void Softmax(const float* logits, float* probs, int n) {
  float max_logit = logits[0];
  for (int i = 1; i < n; i++) {
    if (logits[i] > max_logit) max_logit = logits[i];
  }

  float sum_exp = 0.0f;
  for (int i = 0; i < n; i++) {
    probs[i] = expf(logits[i] - max_logit);
    sum_exp += probs[i];
  }

  if (sum_exp <= 0.0f) {
    for (int i = 0; i < n; i++) probs[i] = 1.0f / n;
    return;
  }

  for (int i = 0; i < n; i++) {
    probs[i] /= sum_exp;
  }
}

bool OutputLooksLikeProbability(const float* values, int n) {
  float sum = 0.0f;

  for (int i = 0; i < n; i++) {
    if (values[i] < -0.05f || values[i] > 1.05f) return false;
    sum += values[i];
  }

  return (sum > 0.80f && sum < 1.20f);
}

void GetInputShape(int* rows, int* cols, int* elements) {
  *elements = input->bytes;

  if (input->type == kTfLiteFloat32) {
    *elements = input->bytes / (int)sizeof(float);
  }

  if (input->dims->size == 4) {
    *rows = input->dims->data[1];
    *cols = input->dims->data[2];
    return;
  }

  *rows = kNumMfcc;
  *cols = (*elements) / kNumMfcc;
  if (*cols <= 0) *cols = 1;
}

float ComputeLagDifferenceEnergy(const int16_t* frame, int frame_len, int lag) {
  if (lag < 1) lag = 1;
  if (lag >= frame_len) lag = frame_len - 1;

  float acc = 0.0f;
  int count = 0;

  for (int i = lag; i < frame_len; i++) {
    acc += fabsf((float)frame[i] - (float)frame[i - lag]);
    count++;
  }

  if (count == 0) return 0.0f;
  return acc / (float)count;
}

void MeasureAudioLevel() {
  float sum_sq = 0.0f;
  float peak = 0.0f;

  for (int i = 0; i < kAudioSampleCount; i++) {
    float x = (float)audio_buffer[i];
    sum_sq += x * x;
    float ax = fabsf(x);
    if (ax > peak) peak = ax;
  }

  last_rms = sqrtf(sum_sq / (float)kAudioSampleCount);
  last_peak = peak;
}

void BuildLiveAudioFeatures() {
  MeasureAudioLevel();

  int rows, cols, feature_elements;
  GetInputShape(&rows, &cols, &feature_elements);

  if (feature_elements > kMaxFeatureElements) {
    feature_elements = kMaxFeatureElements;
  }

  int frame_len = kFrameLength;
  if (frame_len > kAudioSampleCount) frame_len = kAudioSampleCount;

  int hop = 1;
  if (cols > 1) {
    hop = (kAudioSampleCount - frame_len) / (cols - 1);
    if (hop < 1) hop = 1;
  }

  for (int c = 0; c < cols; c++) {
    int start = c * hop;
    if (start + frame_len > kAudioSampleCount) {
      start = kAudioSampleCount - frame_len;
    }

    const int16_t* frame = &audio_buffer[start];

    float sum = 0.0f;
    float sum_abs = 0.0f;
    float sum_sq = 0.0f;
    float peak = 0.0f;
    int zcr = 0;

    for (int i = 0; i < frame_len; i++) {
      float x = (float)frame[i];

      sum += x;
      sum_abs += fabsf(x);
      sum_sq += x * x;

      float ax = fabsf(x);
      if (ax > peak) peak = ax;

      if (i > 0) {
        if ((frame[i - 1] < 0 && frame[i] >= 0) || (frame[i - 1] >= 0 && frame[i] < 0)) {
          zcr++;
        }
      }
    }

    float mean = sum / (float)frame_len;
    float rms = sqrtf(sum_sq / (float)frame_len);
    float mean_abs = sum_abs / (float)frame_len;
    float zcr_rate = (float)zcr / (float)frame_len;

    for (int r = 0; r < rows; r++) {
      float value = 0.0f;

      if (r == 0) {
        value = log1pf(rms);
      } else if (r == 1) {
        value = log1pf(mean_abs);
      } else if (r == 2) {
        value = log1pf(peak);
      } else if (r == 3) {
        value = zcr_rate * 10.0f;
      } else if (r == 4) {
        value = mean / 32768.0f;
      } else {
        int lag = 1 + (r - 5);
        if (lag > 32) lag = 32;
        value = log1pf(ComputeLagDifferenceEnergy(frame, frame_len, lag));
      }

      int out_index = r * cols + c;
      if (out_index < feature_elements) {
        feature_buffer[out_index] = value;
      }
    }
  }

  // Per-window normalization, similar to the notebook MFCC normalization.
  float mean = 0.0f;
  for (int i = 0; i < feature_elements; i++) {
    mean += feature_buffer[i];
  }
  mean /= (float)feature_elements;

  float var = 0.0f;
  for (int i = 0; i < feature_elements; i++) {
    float d = feature_buffer[i] - mean;
    var += d * d;
  }
  var /= (float)feature_elements;

  float stddev = sqrtf(var);
  if (stddev < 1e-6f) stddev = 1.0f;

  for (int i = 0; i < feature_elements; i++) {
    float normalized = (feature_buffer[i] - mean) / stddev;

    if (input->type == kTfLiteInt8) {
      input->data.int8[i] = QuantizeFeature(normalized);
    } else if (input->type == kTfLiteUInt8) {
      int32_t q = (int32_t)roundf(normalized / input->params.scale) + input->params.zero_point;
      if (q < 0) q = 0;
      if (q > 255) q = 255;
      input->data.uint8[i] = (uint8_t)q;
    } else {
      input->data.f[i] = normalized;
    }
  }
}

void ApplyClassCalibration(const float* raw_values, float* calibrated_probs) {
  float logits[kNumClasses];

  // If the model output already looks like probabilities, convert to log-space
  // before applying class calibration. Otherwise treat raw_values as logits.
  if (OutputLooksLikeProbability(raw_values, kNumClasses)) {
    for (int i = 0; i < kNumClasses; i++) {
      float p = raw_values[i];
      if (p < 1e-6f) p = 1e-6f;
      logits[i] = logf(p);
    }
  } else {
    for (int i = 0; i < kNumClasses; i++) {
      logits[i] = raw_values[i];
    }
  }

  // Class calibration. These are intentionally easy to tune in model_settings.h.
  // Positive values make that class more likely. Negative values make it less likely.
  logits[0] += kBackgroundLogitBias;
  logits[1] += kFootstepLogitBias;
  logits[2] += kVehicleLogitBias;

  Softmax(logits, calibrated_probs, kNumClasses);

  // Energy gate: when there is not much audio energy, force background.
  if (last_rms < kMinRmsForAlert) {
    calibrated_probs[0] = 1.0f;
    calibrated_probs[1] = 0.0f;
    calibrated_probs[2] = 0.0f;
  }
}

void SmoothProbabilities(const float* current_probs) {
  for (int i = 0; i < kNumClasses; i++) {
    smoothed_probs[i] =
      kSmoothingAlpha * current_probs[i] +
      (1.0f - kSmoothingAlpha) * smoothed_probs[i];
  }

  float sum = 0.0f;
  for (int i = 0; i < kNumClasses; i++) sum += smoothed_probs[i];

  if (sum > 0.0f) {
    for (int i = 0; i < kNumClasses; i++) smoothed_probs[i] /= sum;
  }
}

int PickClassWithBackgroundMargin(const float* probs) {
  int best_non_bg = 1;
  if (probs[2] > probs[1]) best_non_bg = 2;

  // If footstep/vehicle is close to background, allow it to win.
  // This prevents background from dominating when the event class is nearly tied.
  if (probs[best_non_bg] + kNonBackgroundMargin >= probs[0] &&
      probs[best_non_bg] >= kNonBackgroundMinConfidence &&
      last_rms >= kMinRmsForAlert) {
    return best_non_bg;
  }

  int best = 0;
  for (int i = 1; i < kNumClasses; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}

void PrintTensorInfo() {
  Serial.println();
  Serial.println("=== Tensor info ===");

  Serial.print("Input type: ");
  if (input->type == kTfLiteInt8) Serial.println("int8");
  else if (input->type == kTfLiteUInt8) Serial.println("uint8");
  else if (input->type == kTfLiteFloat32) Serial.println("float32");
  else Serial.println("other");

  Serial.print("Input bytes: ");
  Serial.println(input->bytes);

  Serial.print("Input dims: ");
  for (int i = 0; i < input->dims->size; i++) {
    Serial.print(input->dims->data[i]);
    if (i < input->dims->size - 1) Serial.print(" x ");
  }
  Serial.println();

  Serial.print("Input scale: ");
  Serial.println(input->params.scale, 8);

  Serial.print("Input zero point: ");
  Serial.println(input->params.zero_point);

  Serial.print("Output type: ");
  if (output->type == kTfLiteInt8) Serial.println("int8");
  else if (output->type == kTfLiteUInt8) Serial.println("uint8");
  else if (output->type == kTfLiteFloat32) Serial.println("float32");
  else Serial.println("other");

  Serial.print("Output bytes: ");
  Serial.println(output->bytes);

  Serial.print("Output dims: ");
  for (int i = 0; i < output->dims->size; i++) {
    Serial.print(output->dims->data[i]);
    if (i < output->dims->size - 1) Serial.print(" x ");
  }
  Serial.println();

  Serial.print("Output scale: ");
  Serial.println(output->params.scale, 8);

  Serial.print("Output zero point: ");
  Serial.println(output->params.zero_point);

  Serial.println("===================");
  Serial.println();
}

void RunOneInference() {
  BuildLiveAudioFeatures();

  unsigned long t0 = micros();
  TfLiteStatus invoke_status = interpreter->Invoke();
  unsigned long elapsed_us = micros() - t0;

  if (invoke_status != kTfLiteOk) {
    Serial.println("ERROR: Invoke failed.");
    return;
  }

  float raw[kNumClasses];
  float calibrated[kNumClasses];

  for (int i = 0; i < kNumClasses; i++) {
    raw[i] = DequantizeOutput(i);
  }

  ApplyClassCalibration(raw, calibrated);
  SmoothProbabilities(calibrated);

  int predicted = PickClassWithBackgroundMargin(smoothed_probs);
  float confidence = smoothed_probs[predicted];

  inference_count++;

  Serial.println("--- Live inference result ---");

  Serial.print("Audio RMS: ");
  Serial.print(last_rms, 2);
  Serial.print("   Peak: ");
  Serial.println(last_peak, 2);

  Serial.println("Raw model output:");
  for (int i = 0; i < kNumClasses; i++) {
    Serial.print("  ");
    Serial.print(kClassNames[i]);
    Serial.print(": ");
    Serial.println(raw[i], 4);
  }

  Serial.println("Adjusted + smoothed probabilities:");
  for (int i = 0; i < kNumClasses; i++) {
    Serial.print("  ");
    Serial.print(kClassNames[i]);
    Serial.print(": ");
    Serial.println(smoothed_probs[i], 4);
  }

  Serial.print("Prediction: ");
  Serial.print(kClassNames[predicted]);
  Serial.print("  confidence=");
  Serial.println(confidence, 4);

  Serial.print("Model inference time: ");
  Serial.print(elapsed_us / 1000.0f, 3);
  Serial.println(" ms");

  Serial.print("Inference count: ");
  Serial.println(inference_count);

  if (confidence >= kAlertThreshold && predicted != 0) {
    Serial.print("ALERT: ");
    Serial.print(kClassNames[predicted]);
    Serial.println(" detected");
  }

  Serial.println();
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    ;
  }

  Serial.println("EE446 TinyML Sound Classifier - LIVE PDM Tuned Version");

  tfl_model = tflite::GetModel(sound_model);

  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.print("ERROR: model schema version ");
    Serial.print(tfl_model->version());
    Serial.print(" does not match supported version ");
    Serial.println(TFLITE_SCHEMA_VERSION);
    while (true) delay(1000);
  }

  static tflite::MicroInterpreter static_interpreter(
    tfl_model,
    resolver,
    tensor_arena,
    kTensorArenaSize,
    nullptr,
    nullptr
  );

  interpreter = &static_interpreter;

  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed.");
    Serial.println("Try increasing kTensorArenaSize in model_settings.h.");
    while (true) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  PrintTensorInfo();

  PDM.onReceive(OnPDMdata);

  if (!PDM.begin(1, kAudioSampleRate)) {
    Serial.println("ERROR: Failed to start PDM microphone.");
    while (true) delay(1000);
  }

  PDM.setGain(kPdmGain);

  audio_samples_collected = 0;
  audio_ready = false;

  Serial.println("PDM microphone started.");
  Serial.print("PDM gain: ");
  Serial.println(kPdmGain);
  Serial.println("Listening... results update after each 1-second audio window.");
  Serial.println();
}

void loop() {
  if (audio_ready) {
    PDM.end();

    RunOneInference();

    audio_samples_collected = 0;
    audio_ready = false;

    delay(kPostInferenceDelayMs);

    if (!PDM.begin(1, kAudioSampleRate)) {
      Serial.println("ERROR: Failed to restart PDM microphone.");
      while (true) delay(1000);
    }
    PDM.setGain(kPdmGain);
  }
}
