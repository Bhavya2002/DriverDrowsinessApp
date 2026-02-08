//
//  CameraViewModel.swift
//  DroswyDriverApp
//
//  Created by Bhavya Bhatia on 29/11/2025.
//


import Foundation
import AVFoundation
import Vision
import CoreML
import Combine

final class CameraViewModel: NSObject, ObservableObject {
    // Published properties for UI
    @Published var predictedLabel: String = "Analyzing..."
    @Published var confidence: Double = 0.0
    @Published var isDrowsy: Bool = false

    // Camera session
    let session = AVCaptureSession()

    // Vision
    private var visionModel: VNCoreMLModel?
    private var requests = [VNRequest]()
    
    // MARK: - Stricter Tuning Parameters
    // 1. Window Size: 30 frames to look back (30 frames == 1 second approx.)
    private let smoothingWindow = 30
    
    // 2. Minimum Confidence: Ignore frames where the model is unsure (Confidence < 80%)
    private let minimumConfidenceThreshold: Float = 0.80
    
    // 3. Drowsy Ratio: The percentage of the window to be "Drowsy" to trigger action (75%)
    private let drowsyTriggerRatio: Double = 0.75
    
    // Buffers
    private var recentConfidences: [Double] = []
    private var recentLabels: [String] = []

    private let sessionQueue = DispatchQueue(label: "camera.session.queue")

    override init() {
        super.init()
        setupModel()
        configureSession()
    }
    private func setupModel() {
        do {
            let config = MLModelConfiguration()
            // Model trained using TensorFlow and Keras and then exported to mlmodel using Python's coremltools
            let coreMLModel = try DeepLearningProject(configuration: config).model
            visionModel = try VNCoreMLModel(for: coreMLModel)

            let request = VNCoreMLRequest(model: visionModel!) { [weak self] request, error in
                self?.handleVisionRequest(request: request, error: error)
            }
            request.imageCropAndScaleOption = .centerCrop
            self.requests = [request]
        } catch {
            print("⚠️ Failed to load ML model: \(error)")
        }
    }
    
    private func configureSession() {
        session.sessionPreset = .high

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                   for: .video,
                                                   position: .front) else {
            print("⚠️ No camera available")
            return
        }

        do {
            let input = try AVCaptureDeviceInput(device: device)
            if session.canAddInput(input) {
                session.addInput(input)
            }

            let output = AVCaptureVideoDataOutput()
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            output.setSampleBufferDelegate(self, queue: DispatchQueue(label: "video.frame.queue"))
            output.alwaysDiscardsLateVideoFrames = true

            if session.canAddOutput(output) {
                session.addOutput(output)
            }
            
            if let connection = output.connection(with: .video),
               connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }

        } catch {
            print("⚠️ Error configuring camera session: \(error)")
        }
    }

    func startSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !self.session.isRunning { self.session.startRunning() }
        }
    }

    func stopSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    // MARK: - Prediction Logic
    private func handleVisionRequest(request: VNRequest, error: Error?) {
        guard let results = request.results as? [VNClassificationObservation],
              let best = results.first else {
            return
        }

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }

            // 1. FILTER: Ignore low-confidence frames entirely
            // If the model is less than 80% sure, don't let it add to the buffer.
            guard best.confidence > self.minimumConfidenceThreshold else {
                return
            }

            // 2. BUFFER: Add valid prediction to rolling window
            self.recentConfidences.append(Double(best.confidence))
            self.recentLabels.append(best.identifier)

            // Keep buffer size fixed
            if self.recentConfidences.count > self.smoothingWindow {
                self.recentConfidences.removeFirst()
                self.recentLabels.removeFirst()
            }
            
            // Only calculate if we have filled the buffer (initial warm-up)
            guard self.recentLabels.count >= self.smoothingWindow else {
                self.predictedLabel = "Calibrating..."
                return
            }

            // 3. ANALYSIS: Calculate Ratio of "Drowsy" frames
            // Count how many times "Drowsy" appears in the last 30 frames
            let drowsyCount = self.recentLabels.filter { $0 == "Drowsy" }.count
            let drowsyRatio = Double(drowsyCount) / Double(self.smoothingWindow)

            // 4. DECISION: Is the ratio higher than our threshold? If the ratio is higher than the threshold, predict "Droswy" and "Active" otherwise.
            let isSystemDrowsy = drowsyRatio >= self.drowsyTriggerRatio
            
            self.isDrowsy = isSystemDrowsy
            self.confidence = self.recentConfidences.reduce(0, +) / Double(self.recentConfidences.count)
            
            // Update label based on the decision
            if isSystemDrowsy {
                self.predictedLabel = "Drowsy"
                // This is where the sounds and haptics will go as well. Stated in future plans in the project report.
            } else {
                self.predictedLabel = "Alert"
            }
        }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate
extension CameraViewModel: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let visionModel = visionModel else {
            return
        }

        var options: [VNImageOption: Any] = [:]
        if let cameraData = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) {
            options[.cameraIntrinsics] = cameraData
        }

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: .up,
                                            options: options)

        do {
            try handler.perform(self.requests)
        } catch {
            print("⚠️ Vision request error: \(error)")
        }
    }
}
