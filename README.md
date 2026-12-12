# Project Name

### Sign Language to Text

# Problem being addressed

The National Policy on Persons with Disabilities (2019) sets out the Government of Trinidad and Tobago's commitment to the rights and equal participation of persons with disabilities.

The report identified that:

> "..there is the need for more
widespread training and use of sign language interpreters in public gatherings and for
the broadcast media.."

The application provides an AI powered sign language interpreter for non-speaking citizens to communicate in case of an emergency, such as health, fire, crime, environmental disaster, etc. The initial vocabulary will target 50-100 words covering emergency situations.

The application must be able to be extended to also accommodate for normal situations in public institutions where responses may be fairly standard: such as for public transport, reception, check-ins, pharmacy, hospitals, immigration, etc. The specific vocabulary for each institution must be developed and the model should be trained on these specific vocabularies.

# Intended users

There are two primary users of the application:

- Persons who will use the application to interpret sign language as text

- Non-speaking persons who communicate to persons who do not understand sign language

# Features

- The mobile application will use a camera to track sign language and convert it to text

- The application should also allow the user to tap on pre-written phrases to communicate quickly with the non-speaking person

- For an emergency communication tool, latency and offline reliability are critical. Everything local on the mobile device

# Technologies

The application will be built is C#, .NET and MAUI.

- **Video Capture**: Use OpenCvSharp4 to grab real-time frames from the device camera.

- **Feature Extraction (ONNX)**: Pass frames through pre-trained MediaPipe Palm & Hand Landmark ONNX models using Microsoft.ML.OnnxRuntime. This converts a raw image into 21 (x, y, z) coordinates per hand (63 floats per hand, or 126 floats for two hands).

- **Gesture Classification (ML.NET)**: Feed the normalized landmark coordinates (or a sliding window of frames for motion-based signs) into a fast ML.NET multi-class classifier (SdcaMaximumEntropy) to predict the emergency phrase. The resulting trained model will be stored on the mobile device.

- **Action & Output**: Use the mobile camera to convert to x,y,z coordinates and use the model to display large, high-contrast text on screen

# Installation Requirements

**TODO - Install Mobile APX on phone**

# Build

**TODO - Visual Studio MAUI build**

# How to test

**TODO - Youtube video with sample sign language, use mobile app to test**

# Known limitations

**TODO- Small vocabulary**

# Licensing and third-party acknowledgements

**TODO**

# Link to the demonstration video.

**TODO**

