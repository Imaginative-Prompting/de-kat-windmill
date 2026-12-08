// CPU-only 2-stage Apple Vision person segmentation (full-frame + per-human crops)
// for tools/audit/reproject.mjs. Writes 8-bit grayscale PNG masks (960px wide) to out_dir.
import Foundation
import Vision
import CoreImage
import ImageIO
import UniformTypeIdentifiers

let args = Array(CommandLine.arguments.dropFirst())
if args.count < 2 {
    fputs("usage: person_mask <manifest.json> <out_dir>\n", stderr)
    exit(2)
}

let manifestData = try Data(contentsOf: URL(fileURLWithPath: args[0]))
let pairs = try JSONSerialization.jsonObject(with: manifestData) as! [[String: String]]
let outDir = URL(fileURLWithPath: args[1], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func configureCPU(_ req: VNRequest) {
    if #available(macOS 14.0, *) {
        if let cpu = try? req.supportedComputeStageDevices[.main]?.first(where: { $0.description.lowercased().contains("cpu") }) {
            req.setComputeDevice(cpu, for: .main)
            return
        }
    }
    req.usesCPUOnly = true
}

func makeSegReq(accurate: Bool) -> VNGeneratePersonSegmentationRequest {
    let r = VNGeneratePersonSegmentationRequest()
    r.qualityLevel = accurate ? .accurate : .balanced
    r.outputPixelFormat = kCVPixelFormatType_OneComponent8
    configureCPU(r)
    return r
}

func makeHumanReq(upperBodyOnly: Bool) -> VNDetectHumanRectanglesRequest {
    let r = VNDetectHumanRectanglesRequest()
    r.upperBodyOnly = upperBodyOnly
    configureCPU(r)
    return r
}

let t0 = Date()
var segmented = 0
var cached = 0

for item in pairs {
    guard let srcPath = item["src"], let dstName = item["dst"] else { continue }
    let dstURL = outDir.appendingPathComponent(dstName)
    if FileManager.default.fileExists(atPath: dstURL.path) {
        cached += 1
        continue
    }
    let srcURL = URL(fileURLWithPath: srcPath)
    guard let fullCI = CIImage(contentsOf: srcURL) else { continue }
    let extent = fullCI.extent
    let W = Int(extent.width), H = Int(extent.height)
    if W <= 0 || H <= 0 { continue }

    let outW = 960
    let outH = max(1, Int(round(Double(H) * Double(outW) / Double(W))))
    var acc = [UInt8](repeating: 0, count: outW * outH)

    func mergeBuffer(_ pb: CVPixelBuffer, rectNorm: CGRect) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let pw = CVPixelBufferGetWidth(pb)
        let ph = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) else { return }
        let x0 = max(0, Int(floor(rectNorm.minX * Double(outW))))
        let x1 = min(outW - 1, Int(ceil(rectNorm.maxX * Double(outW))) - 1)
        let y0 = max(0, Int(floor((1.0 - rectNorm.maxY) * Double(outH))))
        let y1 = min(outH - 1, Int(ceil((1.0 - rectNorm.minY) * Double(outH))) - 1)
        if x1 < x0 || y1 < y0 { return }
        let spanX = max(1e-6, rectNorm.width * Double(outW))
        let spanY = max(1e-6, rectNorm.height * Double(outH))
        for y in y0...y1 {
            let fy = (Double(y) + 0.5 - (1.0 - rectNorm.maxY) * Double(outH)) / spanY
            let sy = min(ph - 1, max(0, Int(fy * Double(ph))))
            let rowPtr = base + sy * bpr
            let outRow = y * outW
            for x in x0...x1 {
                let fx = (Double(x) + 0.5 - rectNorm.minX * Double(outW)) / spanX
                let sx = min(pw - 1, max(0, Int(fx * Double(pw))))
                let v = rowPtr[sx]
                if v > acc[outRow + x] { acc[outRow + x] = v }
            }
        }
    }

    // 1. Full-frame pass: person segmentation + full-body and upper-body human detectors
    let segFull = makeSegReq(accurate: false)
    let humFull = makeHumanReq(upperBodyOnly: false)
    let humUpper = makeHumanReq(upperBodyOnly: true)
    let handler = VNImageRequestHandler(ciImage: fullCI, options: [:])
    try? handler.perform([segFull, humFull, humUpper])
    if let obs = segFull.results?.first as? VNPixelBufferObservation {
        mergeBuffer(obs.pixelBuffer, rectNorm: CGRect(x: 0, y: 0, width: 1, height: 1))
    }

    // 2. Per-detected-human expanded crop pass for mid-ground/distant silhouettes
    var boxes: [CGRect] = []
    for obs in (humFull.results ?? []) + (humUpper.results ?? []) where obs.confidence >= 0.35 {
        let b = obs.boundingBox
        // Skip near-duplicate boxes from the two detectors
        let dup = boxes.contains { existing in
            let inter = existing.intersection(b)
            if inter.isNull { return false }
            let unionArea = existing.width * existing.height + b.width * b.height - inter.width * inter.height
            return unionArea > 0 && (inter.width * inter.height) / unionArea > 0.55
        }
        if !dup { boxes.append(b) }
    }

    for b in boxes {
        let padX = max(0.06, b.width * 0.45)
        let padY = max(0.06, b.height * 0.35)
        let rx0 = max(0.0, b.minX - padX)
        let ry0 = max(0.0, b.minY - padY)
        let rx1 = min(1.0, b.maxX + padX)
        let ry1 = min(1.0, b.maxY + padY)
        let normCrop = CGRect(x: rx0, y: ry0, width: rx1 - rx0, height: ry1 - ry0)
        let pxCrop = CGRect(x: rx0 * Double(W), y: ry0 * Double(H),
                            width: normCrop.width * Double(W), height: normCrop.height * Double(H))
        let cropped = fullCI.cropped(to: pxCrop)
        let segCrop = makeSegReq(accurate: false)
        let ch = VNImageRequestHandler(ciImage: cropped, options: [:])
        try? ch.perform([segCrop])
        if let obs = segCrop.results?.first as? VNPixelBufferObservation {
            mergeBuffer(obs.pixelBuffer, rectNorm: normCrop)
        }
    }

    let cs = CGColorSpaceCreateDeviceGray()
    let tmpURL = outDir.appendingPathComponent(".\(dstName).tmp")
    if let prov = CGDataProvider(data: Data(acc) as CFData),
       let cgOut = CGImage(width: outW, height: outH, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: outW,
                           space: cs, bitmapInfo: CGBitmapInfo(rawValue: 0), provider: prov,
                           decode: nil, shouldInterpolate: false, intent: .defaultIntent),
       let dest = CGImageDestinationCreateWithURL(tmpURL as CFURL, UTType.png.identifier as CFString, 1, nil) {
        CGImageDestinationAddImage(dest, cgOut, nil)
        if CGImageDestinationFinalize(dest) {
            try? FileManager.default.removeItem(at: dstURL)
            try? FileManager.default.moveItem(at: tmpURL, to: dstURL)
            segmented += 1
        }
    }
}

let dt = Date().timeIntervalSince(t0)
print(String(format: "person_mask: %d new, %d cached (%d total) in %.2fs", segmented, cached, pairs.count, dt))
