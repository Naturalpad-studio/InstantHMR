// Time a converted Core ML program on the CPU, the GPU and the Neural Engine: the program alone, one person per call.
//
//     swiftc -O tools/bench_coreml.swift -o bench_coreml
//     ./bench_coreml models/coreml/instanthmr-medium-fit1.mlpackage [more.mlpackage ...] [--runs 300]
import CoreML
import CoreVideo
import Foundation

/// Fixed inputs of the right shapes: a synthetic crop, a centred person in a 1280 x 720 frame, the rest pose.
func inputs(for model: MLModel) throws -> MLFeatureProvider {
    let values: [String: [Float]] = ["cliff_cond": [0, 0, 0.5], "crop_box": [280, 0, 720, 720],
                                     "cam": [1100, 640, 360]]
    var features: [String: MLFeatureValue] = [:]
    for (name, input) in model.modelDescription.inputDescriptionsByName {
        if let image = input.imageConstraint {
            var buffer: CVPixelBuffer?
            CVPixelBufferCreate(nil, image.pixelsWide, image.pixelsHigh, kCVPixelFormatType_32BGRA,
                                [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &buffer)
            CVPixelBufferLockBaseAddress(buffer!, [])
            let bytes = CVPixelBufferGetBaseAddress(buffer!)!.assumingMemoryBound(to: UInt8.self)
            for i in 0..<CVPixelBufferGetDataSize(buffer!) {
                bytes[i] = UInt8(truncatingIfNeeded: (i &* 2654435761) >> 13)
            }
            CVPixelBufferUnlockBaseAddress(buffer!, [])
            features[name] = MLFeatureValue(pixelBuffer: buffer!)
        } else if let constraint = input.multiArrayConstraint {
            let array = try MLMultiArray(shape: constraint.shape, dataType: .float32)
            let row = values[name] ?? [0]
            for i in 0..<array.count { array[i] = NSNumber(value: row[i % row.count]) }
            features[name] = MLFeatureValue(multiArray: array)
        }
    }
    return try MLDictionaryFeatureProvider(dictionary: features)
}

/// Median and 90th percentile of `runs` predictions in milliseconds, after a warm-up.
func time(_ compiled: URL, _ units: MLComputeUnits, runs: Int) throws -> (median: Double, p90: Double) {
    let configuration = MLModelConfiguration()
    configuration.computeUnits = units
    let model = try MLModel(contentsOf: compiled, configuration: configuration)
    let input = try inputs(for: model)
    for _ in 0..<max(20, runs / 10) { _ = try model.prediction(from: input) }
    var samples: [Double] = []
    for _ in 0..<runs {
        let start = DispatchTime.now().uptimeNanoseconds
        _ = try model.prediction(from: input)
        samples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
    }
    samples.sort()
    return (samples[runs / 2], samples[runs * 9 / 10])
}

func bench(_ paths: [String], runs: Int) throws {
    print("median (90th percentile) of \(runs) predictions, ms")
    print("program".padding(toLength: 30, withPad: " ", startingAt: 0)
          + "            CPU             GPU   Neural Engine")
    for path in paths {
        let url = URL(fileURLWithPath: path)
        let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
        var line = url.deletingPathExtension().lastPathComponent.padding(toLength: 30, withPad: " ", startingAt: 0)
        for units in [MLComputeUnits.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine] {
            let (median, p90) = try time(compiled, units, runs: runs)
            line += String(format: "%7.2f (%5.2f) ", median, p90)
        }
        print(line)
    }
}

var paths = Array(CommandLine.arguments.dropFirst())
var runs = 300
if let flag = paths.firstIndex(of: "--runs"), flag + 1 < paths.count {
    runs = Int(paths[flag + 1]) ?? runs
    paths.removeSubrange(flag...flag + 1)
}
if paths.isEmpty {
    print("usage: bench_coreml program.mlpackage [more.mlpackage ...] [--runs 300]")
    exit(2)
}
do { try bench(paths, runs: runs) } catch { print("error: \(error)"); exit(1) }
