//
//  ContentView.swift
//  DroswyDriverApp
//
//  Created by Bhavya Bhatia on 29/11/2025.
//

import SwiftUI

// Constructing the entire view stack of the app (CameraView, Labels)
struct ContentView: View {
    @StateObject private var viewModel = CameraViewModel()

    var body: some View {
        ZStack {
            // Camera preview
            CameraPreview(session: viewModel.session)
                .ignoresSafeArea()

            // Overlay with prediction
            VStack {
                Spacer()
                VStack(spacing: 8) {
                    Text("Driver State")
                        .font(.headline)
                        .foregroundColor(.white.opacity(0.8))

                    Text(viewModel.predictedLabel)
                        .font(.largeTitle)
                        .fontWeight(.bold)
                        .foregroundColor(.white)

                    if viewModel.confidence > 0 {
                        Text(String(format: "Confidence: %.1f%%", viewModel.confidence * 100))
                            .foregroundColor(.white.opacity(0.9))
                    }
                }
                .padding()
                .frame(maxWidth: .infinity)
                .background(viewModel.isDrowsy ? Color.red.opacity(0.7) : Color.green.opacity(0.7))
                .cornerRadius(16)
                .padding()
            }
        }
        .onAppear {
            viewModel.startSession()
        }
        .onDisappear {
            viewModel.stopSession()
        }
    }
}
