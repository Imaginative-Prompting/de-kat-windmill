// Person masks for the frames (the block gate's VISITOR cause): Apple Vision person segmentation, accurate quality.
//   swiftc -O tools/track/people.swift -o local/bin/people && local/bin/people <frames dir of NNNNNN.jpg> <out dir> [--every n]
// Writes <out>/NNNNNN.png (8-bit, 255 = person) at the frame's own size. Vision needs the GPU: run it outside any sandbox
// that hides it. A frame Vision can't read is written as an empty mask and listed on stderr (never retried in a loop).
import Foundation
import Vision
import CoreImage
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count >= 3 else { FileHandle.standardError.write("usage: people <frames dir> <out dir> [--every n]\n".data(using: .utf8)!); exit(2) }
let inDir = URL(fileURLWithPath: args[1]), outDir = URL(fileURLWithPath: args[2])
var every = 1
if let i = args.firstIndex(of: "--every"), i + 1 < args.count, let n = Int(args[i + 1]) { every = max(1, n) }
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
let names = (try FileManager.default.contentsOfDirectory(atPath: inDir.path)).filter { $0.hasSuffix(".jpg") }.sorted()
let ctx = CIContext(options: [.useSoftwareRenderer: false])
let grey = CGColorSpaceCreateDeviceGray()
var done = 0, failed = 0
let t0 = Date()
for (k, name) in names.enumerated() where k % every == 0 {
  let src = inDir.appendingPathComponent(name)
  let out = outDir.appendingPathComponent(String(name.dropLast(4)) + ".png")
  guard let isrc = CGImageSourceCreateWithURL(src as CFURL, nil), let cg = CGImageSourceCreateImageAtIndex(isrc, 0, nil) else { failed += 1; continue }
  let w = cg.width, h = cg.height
  let req = VNGeneratePersonSegmentationRequest()
  req.qualityLevel = .accurate
  req.outputPixelFormat = kCVPixelFormatType_OneComponent8
  var maskImage: CGImage? = nil
  do {
    try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    if let buf = req.results?.first?.pixelBuffer {
      let ci = CIImage(cvPixelBuffer: buf)
      let sx = CGFloat(w) / ci.extent.width, sy = CGFloat(h) / ci.extent.height
      let scaled = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
      maskImage = ctx.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: w, height: h), format: .L8, colorSpace: grey)
    }
  } catch { FileHandle.standardError.write("vision failed on \(name): \(error)\n".data(using: .utf8)!); failed += 1 }
  if maskImage == nil {
    // An empty mask: no person explained here.
    let bytes = [UInt8](repeating: 0, count: w * h)
    let prov = CGDataProvider(data: Data(bytes) as CFData)!
    maskImage = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w, space: grey, bitmapInfo: CGBitmapInfo(rawValue: 0),
                        provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
  }
  guard let dest = CGImageDestinationCreateWithURL(out as CFURL, UTType.png.identifier as CFString, 1, nil) else { failed += 1; continue }
  CGImageDestinationAddImage(dest, maskImage!, nil)
  CGImageDestinationFinalize(dest)
  done += 1
}
print("{\"masks\": \(done), \"failed\": \(failed), \"seconds\": \(String(format: "%.1f", Date().timeIntervalSince(t0)))}")
