import Foundation
import Metal

protocol DirectMetalModel {
    // Encode a whole batch and return its shared output buffer in bridge.h order.
    func encode(_ encoder: MTLComputeCommandEncoder, batch: Int,
                spatial: UnsafePointer<Float>, global: UnsafePointer<Float>) -> MTLBuffer?
}

// The tensor bridge only asks for policy and scalar values. Keep a whole
// prediction on one backend, building the graph only when needed.
public final class GameMetalHandle {
    private let makeGraph: () -> MPSGraphModelHandle?
    private var graph: MPSGraphModelHandle?
    private var direct: (model: any DirectMetalModel, queue: MTLCommandQueue)?
    private let outputStride: Int

    init?(modelDesc: SWModelDesc, nnXLen: Int32, nnYLen: Int32,
          optimizeIdentityMask: Bool, useFP16: Bool, packY: Bool, packYavalath: Bool) {
        outputStride = Int(nnXLen) * Int(nnYLen) + 6
        makeGraph = {
            MPSGraphModelHandle(modelDesc: modelDesc, nnXLen: nnXLen, nnYLen: nnYLen,
                       optimizeIdentityMask: optimizeIdentityMask, useFP16: useFP16,
                       packY: packY, packYavalath: packYavalath)
        }
        if #available(macOS 26.0, *), useFP16, !optimizeIdentityMask, nnXLen == nnYLen,
           ProcessInfo.processInfo.environment["KATAGOMO_METAL_PACKED_TRUNK"] != "0",
           let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.metal4),
           let queue = device.makeCommandQueue() {
            let width = Int(nnXLen)
            if let transformer = PackedMetalTrunk(device: device, model: modelDesc,
                                                   width: width, packY: packY, packYavalath: packYavalath) {
                direct = (transformer, queue)
                printError("Metal backend: direct transformer enabled")
            } else if !packY, !packYavalath,
                      let cnn = MetalCNN(device: device, model: modelDesc, width: width) {
                direct = (cnn, queue)
                printError("Metal backend: direct CNN enabled")
            }
            if direct != nil { return }
        }
        graph = makeGraph()
        if graph == nil { return nil }
    }

    public func evaluateTensor(_ spatial: UnsafePointer<Float>, _ global: UnsafePointer<Float>,
                               _ output: UnsafeMutablePointer<Float>, _ batch: Int) -> Bool {
        guard let direct else { return false }
        let ok = autoreleasepool {
            guard let command = direct.queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else { return false }
            let result = direct.model.encode(encoder, batch: batch, spatial: spatial, global: global)
            encoder.endEncoding()
            guard let result else { return false }
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error {
                printError("Metal backend: direct inference failed: \(error)")
                return false
            }
            output.update(from: result.contents().assumingMemoryBound(to: Float.self), count: batch * outputStride)
            return true
        }
        if ok { return true }

        // The bridge retries the same inputs on the graph when we return false.
        self.direct = nil
        printError("Metal backend: switching to MPSGraph")
        return false
    }

    public func apply(
        input: UnsafeMutablePointer<Float>, inputGlobal: UnsafeMutablePointer<Float>,
        inputMeta: UnsafeMutablePointer<Float>, policy: UnsafeMutablePointer<Float>,
        policyPass: UnsafeMutablePointer<Float>, value: UnsafeMutablePointer<Float>,
        scoreValue: UnsafeMutablePointer<Float>, ownership: UnsafeMutablePointer<Float>, batchSize: Int
    ) -> Bool {
        // Wait until evaluateTensor has released the direct workspace before
        // allocating the graph for a retry.
        if graph == nil { graph = makeGraph() }
        guard let graph else { return false }
        return graph.apply(input: input, inputGlobal: inputGlobal, inputMeta: inputMeta,
                           policy: policy, policyPass: policyPass, value: value, scoreValue: scoreValue,
                           ownership: ownership, batchSize: batchSize)
    }
}

/// Create a GPU-only Metal compute handle.
public func createMPSGraphOnlyHandle(
    modelDesc: SWModelDesc,
    serverThreadIdx: Int,
    requireExactNNLen: Bool,
    context: MetalComputeContext
) -> GameMetalHandle? {
    guard let mpsGraphHandle = GameMetalHandle(
        modelDesc: modelDesc,
        nnXLen: context.nnXLen,
        nnYLen: context.nnYLen,
        optimizeIdentityMask: requireExactNNLen,
        useFP16: context.useFP16,
        packY: context.packY,
        packYavalath: context.packYavalath
    ) else {
        printError("Metal backend \(serverThreadIdx): Failed to create GPU handle")
        return nil
    }

    return mpsGraphHandle
}
