import Foundation
import Metal

final class PackedMetalTrunk: DirectMetalModel {
    private static let projectionTile = 64

    private struct Dimensions {
        static let headSize = 32
        let channels: Int
        let inner: Int
        let hidden: Int
        var heads: Int { inner / Self.headSize }

        init?(_ descriptor: SWTrunkDesc) {
            guard let first = descriptor.blockDescriptors.first as? SWNestedBottleneckResidualBlockDesc,
                  let ffn = first.blockDescriptors.dropFirst().first as? SWTransformerFFNBlockDesc else { return nil }
            channels = descriptor.initialConv.outChannels.intValue
            inner = first.preConv.outChannels.intValue
            hidden = ffn.ffnChannels
            guard descriptor.initialMatMul.outChannels.intValue == channels,
                  inner > 0, inner <= channels, hidden > 0,
                  channels.isMultiple(of: 32), inner.isMultiple(of: Self.headSize),
                  hidden.isMultiple(of: 32) else { return nil }
        }
    }

    private struct Affine {
        let norm: MTLBuffer
        let projection: MTLBuffer
    }

    private struct AttentionFFN {
        let attentionNorm: MTLBuffer
        let attentionEpsilon: Float
        let qkv: MTLBuffer
        // Interleaved cosine/sine for RoPE, or per-geometry attention bias for Bent-Y.
        let position: MTLBuffer
        let attentionOut: MTLBuffer
        let ffnNorm: MTLBuffer
        let ffnEpsilon: Float
        let up: MTLBuffer
        let down: MTLBuffer
    }

    private struct Block {
        let pre: Affine
        let pairs: [AttentionFFN]
        let post: Affine
    }

    private struct Buffers {
        let capacity: Int
        let results: MTLBuffer
        let trunk: MTLBuffer
        let mask: MTLBuffer
        let stem: PackedMetalStem.Buffers
        let inner: MTLBuffer
        let pools: MTLBuffer
        let normalized: MTLBuffer
        let hidden: MTLBuffer
        let projected: MTLBuffer
        let qkv: [MTLBuffer]
        let geometryRows: MTLBuffer?
    }

    let points: Int
    private let dimensions: Dimensions
    private let device: MTLDevice
    private let stem: PackedMetalStem
    private let readout: Readout
    private let graphCounts: MTLBuffer?
    private let graphCount: Int
    private let pipelines: [String: MTLComputePipelineState]
    private let blocks: [Block]
    private var buffers: Buffers?

    @available(macOS 26.0, *)
    init?(device: MTLDevice, model: SWModelDesc, width: Int, packY: Bool, packYavalath: Bool) {
        let descriptor = model.trunk
        guard let dimensions = Dimensions(descriptor),
              (descriptor.sgfMetadataEncoder?.numInputMetaChannels ?? 0) == 0 else { return nil }
        let geometries = descriptor.blockDescriptors.compactMap(BlockStack.graphGeometry).first
        let sizes = geometries?.keys.filter { $0 <= width }.sorted() ?? []
        let sequence: IndexedBoardSequence
        if let geometries {
            guard let size = sizes.last, let geometry = geometries[size] else { return nil }
            let map = BentYSequence.canvasPoints(geometry, size: size, width: width)
            sequence = IndexedBoardSequence(width: width, points: map)
        } else if packY {
            sequence = .triangle(width: width)
        } else if packYavalath {
            sequence = .yavalath(width: width)
        } else {
            sequence = IndexedBoardSequence(width: width, points: Array(0..<(width * width)))
        }
        let points = sequence.points.count
        guard points >= 2, dimensions.inner >= 96, dimensions.hidden >= 32,
              let stem = PackedMetalStem(device: device, sequence: sequence, convolution: descriptor.initialConv,
                                         global: descriptor.initialMatMul, geometries: geometries, sizes: sizes),
              let readout = Self.makeReadout(device, model, dimensions.channels, width) else { return nil }
        var blocks: [Block] = []
        for item in descriptor.blockDescriptors {
            guard let block = item as? SWNestedBottleneckResidualBlockDesc,
                  block.preActivation == .silu, block.postActivation == .silu,
                  block.preConv.inChannels.intValue == dimensions.channels,
                  block.preConv.outChannels.intValue == dimensions.inner,
                  block.postConv.inChannels.intValue == dimensions.inner,
                  block.postConv.outChannels.intValue == dimensions.channels,
                  let pre = Self.affine(device, block.preBN, block.preConv),
                  let post = Self.affine(device, block.postBN, block.postConv),
                  !block.blockDescriptors.isEmpty, block.blockDescriptors.count.isMultiple(of: 2)
            else { return nil }
            var pairs: [AttentionFFN] = []
            for index in stride(from: 0, to: block.blockDescriptors.count, by: 2) {
                guard let attention = block.blockDescriptors[index] as? SWTransformerAttentionBlockDesc,
                      let ffn = block.blockDescriptors[index + 1] as? SWTransformerFFNBlockDesc,
                      let pair = Self.makePair(device, attention, ffn, dimensions, sequence, geometries, sizes)
                else { return nil }
                pairs.append(pair)
            }
            blocks.append(Block(pre: pre, pairs: pairs, post: post))
        }

        let graphBias = geometries != nil
        let graphCounts = geometries.flatMap { map in
            Self.upload(device, sizes.compactMap { map[$0].map { UInt32($0.points.count) } })
        }
        guard !graphBias || graphCounts != nil else { return nil }
        guard let pipelines = Self.makePipelines(device, dimensions, rotateQK: !graphBias) else { return nil }
        self.device = device
        self.points = points
        self.dimensions = dimensions
        self.graphCounts = graphCounts
        graphCount = sizes.count
        self.pipelines = pipelines
        self.blocks = blocks
        self.stem = stem
        self.readout = readout
    }

    private static func makePair(
        _ device: MTLDevice, _ attention: SWTransformerAttentionBlockDesc, _ ffn: SWTransformerFFNBlockDesc,
        _ dimensions: Dimensions, _ sequence: IndexedBoardSequence,
        _ geometries: [Int: GraphAttentionGeometry]?, _ sizes: [Int]
    ) -> AttentionFFN? {
        let inner = dimensions.inner
        let hidden = dimensions.hidden
        let qkv = [attention.qProj, attention.kProj, attention.vProj]
        let up = [ffn.linear1, ffn.linearGate]
        func matches(_ projection: SWMatMulLayerDesc, _ input: Int, _ output: Int) -> Bool {
            projection.inChannels.intValue == input && projection.outChannels.intValue == output
        }
        guard attention.numHeads == dimensions.heads, attention.numKVHeads == dimensions.heads,
              attention.qHeadDim == Dimensions.headSize, attention.vHeadDim == Dimensions.headSize,
              attention.preLN.numChannels.intValue == inner,
              qkv.allSatisfy({ matches($0, inner, inner) }), matches(attention.outProj, inner, inner),
              ffn.useSwiGLU, ffn.numChannels == inner, ffn.ffnChannels == hidden,
              ffn.preLN.numChannels.intValue == inner, up.allSatisfy({ matches($0, inner, hidden) }),
              matches(ffn.linear2, hidden, inner),
              let position = positionData(device, attention, dimensions, sequence, geometries, sizes),
              let qkvBuffer = projection(device, qkv, splitPairs: true),
              let outputBuffer = projection(device, [attention.outProj]),
              let upBuffer = projection(device, up),
              let downBuffer = projection(device, [ffn.linear2]),
              let attentionNorm = upload(device, attention.preLN.weight, inner),
              let ffnNorm = upload(device, ffn.preLN.weight, inner)
        else { return nil }
        return AttentionFFN(attentionNorm: attentionNorm, attentionEpsilon: attention.preLN.epsilon,
            qkv: qkvBuffer, position: position, attentionOut: outputBuffer, ffnNorm: ffnNorm,
            ffnEpsilon: ffn.preLN.epsilon, up: upBuffer, down: downBuffer)
    }

    private static func positionData(
        _ device: MTLDevice, _ attention: SWTransformerAttentionBlockDesc, _ dimensions: Dimensions,
        _ sequence: IndexedBoardSequence, _ geometries: [Int: GraphAttentionGeometry]?, _ sizes: [Int]
    ) -> MTLBuffer? {
        let heads = dimensions.heads
        if let geometries {
            guard !attention.useRope, let layerGeometry = attention.graphGeometry,
                  sizes == layerGeometry.keys.filter({ $0 <= sequence.width }).sorted() else { return nil }
            let points = sequence.points.count
            var biases = [Float16](repeating: 0, count: sizes.count * heads * points * points)
            for (index, size) in sizes.enumerated() {
                guard let geometry = layerGeometry[size], geometry.points == geometries[size]?.points else { return nil }
                let count = geometry.points.count
                guard count <= points, geometry.bias.count == heads * count * count else { return nil }
                for head in 0..<heads {
                    for query in 0..<count {
                        let start = (head * count + query) * count
                        let dest = ((index * heads + head) * points + query) * points
                        for key in 0..<count { biases[dest + key] = Float16(geometry.bias[start + key]) }
                    }
                }
            }
            return upload(device, biases)
        }

        let pairs = dimensions.inner / 2
        guard attention.graphGeometry == nil, attention.useRope, attention.learnableRope,
              attention.ropeNumKVHeads == heads, attention.ropeNumPairs == Dimensions.headSize / 2,
              let frequencies = attention.ropeFreqs else { return nil }
        var phases: [SIMD2<Float>] = []
        phases.reserveCapacity(sequence.points.count * pairs)
        for point in sequence.points {
            let x = Float(point % sequence.width)
            let y = Float(point / sequence.width)
            for pair in 0..<pairs {
                let angle = x * frequencies[2 * pair] + y * frequencies[2 * pair + 1]
                phases.append(SIMD2(cosf(angle), sinf(angle)))
            }
        }
        return upload(device, phases)
    }

    @available(macOS 26.0, *)
    private static func makePipelines(
        _ device: MTLDevice, _ dimensions: Dimensions, rotateQK: Bool
    ) -> [String: MTLComputePipelineState]? {
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        let definitions = """
        #define PROJECTION_TILE \(Self.projectionTile)
        #define TRUNK_CHANNELS \(dimensions.channels)
        #define INNER_CHANNELS \(dimensions.inner)
        #define FFN_CHANNELS \(dimensions.hidden)
        #define HEAD_SIZE \(Dimensions.headSize)

        """
        do {
            let library = try device.makeLibrary(source: definitions + PackedMetalShaders.trunk, options: options)
            var names = ["packedAttention", "affineSilu", "rmsNorm"]
            names += ["tipStats", "tipNormalize", "headProducts", "headPool", "headReadout", "headPolicy"]
            if !rotateQK { names.append("graphMaskRows") }
            names += ["pre", "qkv", "attentionProjection", "up", "down", "blockProjection"]
            var result: [String: MTLComputePipelineState] = [:]
            let constants = MTLFunctionConstantValues()
            var rotate = rotateQK
            constants.setConstantValue(&rotate, type: .bool, index: 0)
            for name in names {
                let function = name == "qkv" || name == "packedAttention" || name == "headPolicy"
                    ? try library.makeFunction(name: name, constantValues: constants)
                    : library.makeFunction(name: name)
                guard let function else { return nil }
                let pipeline = try device.makeComputePipelineState(function: function)
                let singleSIMDGroup =
                    ["rmsNorm", "graphMaskRows", "packedAttention", "headProducts", "headPool", "headPolicy"].contains(name)
                let threads = name == "headReadout" ? 160 : (singleSIMDGroup ? 32 : 128)
                guard pipeline.threadExecutionWidth == 32,
                      pipeline.maxTotalThreadsPerThreadgroup >= threads else { return nil }
                result[name] = pipeline
            }
            return result
        } catch {
            printError("Metal backend: transformer kernels unavailable: \(error)")
            return nil
        }
    }

    static func upload<T>(_ device: MTLDevice, _ values: [T]) -> MTLBuffer? {
        values.withUnsafeBufferPointer { pointer in
            guard let base = pointer.baseAddress, !pointer.isEmpty else { return nil }
            return device.makeBuffer(bytes: base, length: pointer.count * MemoryLayout<T>.stride, options: .storageModeShared)
        }
    }

    private static func upload(_ device: MTLDevice, _ values: UnsafeMutablePointer<Float>, _ count: Int) -> MTLBuffer? {
        device.makeBuffer(bytes: values, length: count * MemoryLayout<Float>.stride, options: .storageModeShared)
    }

    private static func projection(
        _ device: MTLDevice, _ descriptors: [SWMatMulLayerDesc], splitPairs: Bool = false
    ) -> MTLBuffer? {
        let inputs = descriptors[0].inChannels.intValue
        let outputs = descriptors.reduce(0) { $0 + $1.outChannels.intValue }
        var weights: [Float16] = []
        weights.reserveCapacity(inputs * outputs)
        // Store even and odd channels separately so a projection tile can rotate each pair.
        let step = splitPairs ? 2 : 1
        for input in 0..<inputs {
            for parity in 0..<step {
                for descriptor in descriptors {
                    let count = descriptor.outChannels.intValue
                    for output in stride(from: parity, to: count, by: step) {
                        weights.append(Float16(descriptor.weights[input * count + output]))
                    }
                }
            }
        }
        return upload(device, weights)
    }

    private static func affine(
        _ device: MTLDevice, _ norm: SWBatchNormLayerDesc, _ conv: SWConvLayerDesc
    ) -> Affine? {
        let input = conv.inChannels.intValue
        let output = conv.outChannels.intValue
        guard conv.isPointwise, conv.dilationX == 1, conv.dilationY == 1,
              norm.numChannels.intValue == input else { return nil }
        let values = Array(UnsafeBufferPointer(start: norm.mergedScale, count: input)) +
                     Array(UnsafeBufferPointer(start: norm.mergedBias, count: input))
        let weights = (0..<input * output).map { Float16(conv.weights[($0 % output) * input + $0 / output]) }
        guard let affine = upload(device, values), let projection = upload(device, weights) else { return nil }
        return Affine(norm: affine, projection: projection)
    }

    private func prepare(batch: Int) -> Buffers? {
        if let buffers, buffers.capacity >= batch { return buffers }
        buffers = nil
        let rows = batch * points
        let channels = dimensions.channels
        let inner = dimensions.inner
        let hidden = dimensions.hidden
        let graphBias = graphCounts != nil
        // Metal tiles use signed 32-bit indices into the flattened buffers.
        guard rows <= Int(Int32.max) / max(channels, hidden) else { return nil }
        func allocate(_ bytes: Int) -> MTLBuffer? {
            Self.scratchBuffer(device, length: bytes, options: .storageModePrivate)
        }
        let geometryRows = graphBias ? allocate(batch * 4) : nil
        guard !graphBias || geometryRows != nil,
              let stemBuffers = stem.makeBuffers(batch: batch),
              let results = Self.scratchBuffer(device, length: batch * readout.floats * 4, options: .storageModeShared),
              let trunk = allocate(rows * channels * 4),
              let mask = allocate(rows * 4),
              let innerBuffer = allocate(rows * inner * 4),
              let pools = allocate(batch * 192 * 4),
              let normalized = allocate(rows * channels * 2),
              let hiddenBuffer = allocate(rows * hidden * 2),
              let projected = allocate(rows * inner * 2),
              let query = allocate(rows * inner * 2),
              let key = allocate(rows * inner * 2),
              let value = allocate(rows * inner * 2)
        else { return nil }
        // The spatial policy can have holes for non-square games.
        memset(results.contents(), 0, results.length)
        buffers = Buffers(capacity: batch, results: results, trunk: trunk, mask: mask, stem: stemBuffers,
                          inner: innerBuffer, pools: pools, normalized: normalized, hidden: hiddenBuffer,
                          projected: projected, qkv: [query, key, value], geometryRows: geometryRows)
        return buffers
    }

    fileprivate static func scratchBuffer(_ device: MTLDevice, length: Int, options: MTLResourceOptions) -> MTLBuffer? {
        guard length <= device.maxBufferLength else { return nil }
        return device.makeBuffer(length: length, options: options)
    }

    func encode(_ encoder: MTLComputeCommandEncoder, batch: Int,
                spatial: UnsafePointer<Float>, global: UnsafePointer<Float>) -> MTLBuffer? {
        guard let b = prepare(batch: batch) else { return nil }
        let rows = batch * points
        let points = UInt32(self.points)
        stem.stage(b.stem, spatial: spatial, global: global, batch: batch)
        if let counts = graphCounts, let selection = b.geometryRows {
            dispatch(encoder, "graphMaskRows", [b.stem.spatial, counts, selection], groups: batch,
                     params: [UInt32(stem.area), UInt32(graphCount), UInt32(stem.inputStride)])
        }
        stem.encode(to: encoder, buffers: b.stem, geometry: b.geometryRows ?? b.mask,
                    output: b.trunk, mask: b.mask, patches: b.normalized, batch: batch)
        let inner = b.inner
        for block in blocks {
            dispatch(encoder, "affineSilu", [b.trunk, block.pre.norm, b.mask, b.normalized],
                     threads: rows * (dimensions.channels / 4), params: [UInt32(dimensions.channels / 4)])
            project(encoder, "pre", [b.normalized, block.pre.projection, inner],
                    rows: rows, columns: dimensions.inner)
            for pair in block.pairs {
                dispatch(encoder, "rmsNorm", [inner, pair.attentionNorm, b.mask, b.normalized],
                         groups: rows, params: [pair.attentionEpsilon.bitPattern])
                project(encoder, "qkv", [b.normalized, pair.qkv, pair.position] + b.qkv,
                        rows: rows, columns: dimensions.inner / 2, sections: 3, extra: [points])
                bind(encoder, "packedAttention",
                    b.qkv + [b.mask, b.projected, b.geometryRows ?? b.mask, pair.position], [points])
                encoder.dispatchThreadgroups(MTLSize(width: (Int(points) + 15) / 16, height: dimensions.heads, depth: batch),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                project(encoder, "attentionProjection", [b.projected, pair.attentionOut, inner],
                        rows: rows, columns: dimensions.inner)
                dispatch(encoder, "rmsNorm", [inner, pair.ffnNorm, b.mask, b.normalized],
                         groups: rows, params: [pair.ffnEpsilon.bitPattern])
                project(encoder, "up", [b.normalized, pair.up, b.hidden], rows: rows, columns: dimensions.hidden)
                project(encoder, "down", [b.hidden, pair.down, inner],
                        rows: rows, columns: dimensions.inner)
            }
            dispatch(encoder, "affineSilu", [inner, block.post.norm, b.mask, b.normalized],
                     threads: rows * (dimensions.inner / 4), params: [UInt32(dimensions.inner / 4)])
            project(encoder, "blockProjection", [b.normalized, block.post.projection, b.trunk],
                    rows: rows, columns: dimensions.channels)
        }
        encodeReadout(encoder, b, batch, rows)
        return b.results
    }

    // The three pointwise head projections consume the same normalized trunk.
    private struct Readout {
        let area: Int
        let projection: MTLBuffer
        let weights: MTLBuffer
        var floats: Int { area + 6 }
    }

    private static func makeReadout(
        _ device: MTLDevice, _ model: SWModelDesc, _ channels: Int, _ width: Int
    ) -> Readout? {
        let p = model.policyHead
        let v = model.valueHead
        let rms = model.trunk.trunkTipRMSNorm
        let conv = [p.p1Conv, p.g1Conv, v.v1Conv]
        guard model.trunk.trunkNormKind == TRUNK_NORM_KIND_RMSNORM,
              p.p2Conv.isPointwise, conv.allSatisfy({ $0.isPointwise }),
              rms.spatial, let gamma = rms.gamma, let beta = rms.beta,
              model.trunk.trunkTipActivation == .silu,
              conv.allSatisfy({ $0.inChannels.intValue == channels && $0.outChannels.intValue == 32 }),
              p.g1Activation == .silu, p.p1Activation == .silu, p.passActivation == .identity,
              v.v1Activation == .silu, v.v2Activation == .silu,
              p.p2Conv.inChannels.intValue == 32, p.p2Conv.outChannels.intValue == 2,
              p.gpoolToBiasMul.outChannels.intValue == 32, p.gpoolToPassMul.outChannels.intValue == 32,
              let passBias = p.gpoolToPassBias, let passOut = p.gpoolToPassMul2,
              passOut.outChannels.intValue == 2, v.v2Mul.outChannels.intValue == 80, v.v3Mul.outChannels.intValue == 3,
              v.sv3Mul.outChannels.intValue == 6 else { return nil }
        var projection: [Float16] = []
        for i in 0..<channels {
            for layer in conv {
                for j in 0..<32 { projection.append(Float16(layer.weights[j * channels + i])) }
            }
        }
        // Row order and sizes mirror the ReadoutWeights fields.
        var weights: [Float] = []
        func append(_ ptr: UnsafeMutablePointer<Float>, _ count: Int) {
            weights.append(contentsOf: UnsafeBufferPointer(start: ptr, count: count))
        }
        append(gamma, channels)
        append(beta, channels)
        for norm in [p.g1BN, v.v1BN, p.p1BN] {
            append(norm.mergedScale, 32)
            append(norm.mergedBias, 32)
        }
        for i in 0..<64 { weights.append(Float(Float16(p.p2Conv.weights[i]))) }
        for i in 0..<96 {
            append(p.gpoolToBiasMul.weights + i * 32, 32)
            append(p.gpoolToPassMul.weights + i * 32, 32)
            append(v.v2Mul.weights + i * 80, 80)
        }
        append(passBias.weights, 32)
        append(v.v2Bias.weights, 80)
        append(passOut.weights, 64)
        append(v.v3Mul.weights, 240)
        append(v.sv3Mul.weights, 480)
        append(v.v3Bias.weights, 3)
        append(v.sv3Bias.weights, 6)
        weights.append(rms.epsilon)
        guard let packed = Self.upload(device, projection),
              let floats = Self.upload(device, weights) else { return nil }
        return Readout(area: width * width, projection: packed, weights: floats)
    }

    private func encodeReadout(_ encoder: MTLComputeCommandEncoder, _ b: Buffers, _ batch: Int, _ rows: Int) {
        let h = readout, dst = b.results
        let points = UInt32(self.points), area = UInt32(h.area)
        // Reuse the completed trunk's scratch. Stats, projections, pools and biases do not overlap.
        let stats = b.projected, proj = b.inner, pools = b.pools, bias = b.hidden
        func run(_ name: String, _ buffers: [MTLBuffer], _ params: [UInt32], _ groups: Int,
                 _ width: Int, _ columns: Int = 1) {
            bind(encoder, name, buffers, params)
            encoder.dispatchThreadgroups(MTLSize(width: columns, height: groups, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        }
        run("tipStats", [b.trunk, b.mask, h.weights, stats], [points], 1, 128, batch)
        dispatch(encoder, "tipNormalize", [b.trunk, b.mask, h.weights, stats, b.normalized],
                 threads: rows * dimensions.channels, params: [points])
        run("headProducts", [b.normalized, h.projection, proj], [UInt32(rows)], (rows + 31) / 32, 32, 3)
        dispatch(encoder, "headPool", [proj, b.mask, h.weights, stats, pools], groups: batch * 32, params: [points])
        run("headReadout", [pools, h.weights, bias, dst], [area], 1, 160, batch)
        // A row can switch geometry between calls, changing which policy cells are holes.
        if graphCounts != nil { memset(dst.contents(), 0, batch * h.floats * MemoryLayout<Float>.stride) }
        dispatch(encoder, "headPolicy", [proj, b.mask, h.weights, bias, stem.playable, dst, b.geometryRows ?? b.mask],
                 groups: rows, params: [points, area])
    }

    private func bind(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [MTLBuffer], _ params: [UInt32]
    ) {
        encoder.setComputePipelineState(pipelines[name]!)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        for (index, value) in params.enumerated() {
            var value = value
            encoder.setBytes(&value, length: MemoryLayout<UInt32>.stride, index: buffers.count + index)
        }
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [MTLBuffer],
        threads: Int = 0, groups: Int = 0, params: [UInt32] = []
    ) {
        bind(encoder, name, buffers, params)
        if groups > 0 {
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    private func project(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [MTLBuffer],
        rows: Int, columns: Int, sections: Int = 1, extra: [UInt32] = []
    ) {
        let tile = Self.projectionTile
        bind(encoder, name, buffers, extra + [UInt32(rows)])
        encoder.dispatchThreadgroups(MTLSize(width: sections * ((columns + tile - 1) / tile),
                                             height: (rows + tile - 1) / tile, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

private final class PackedMetalStem {
    private struct Parameters {
        let area: UInt32
        let points: UInt32
        let inputChannels: UInt32
        let outputChannels: UInt32
        let globalChannels: UInt32
    }

    struct Buffers {
        let spatial: MTLBuffer
        let global: MTLBuffer
        let bias: MTLBuffer
    }

    private let device: MTLDevice
    private let parameters: Parameters
    private let globalPipeline: MTLComputePipelineState
    private let packPipeline: MTLComputePipelineState
    private let stemPipeline: MTLComputePipelineState
    private let globalWeights: MTLBuffer
    private let stemWeights: MTLBuffer
    private let stencil: MTLBuffer
    let playable: MTLBuffer
    let depth: Int
    var area: Int { Int(parameters.area) }
    var inputStride: Int { area * Int(parameters.inputChannels) }

    @available(macOS 26.0, *)
    init?(device: MTLDevice, sequence: IndexedBoardSequence, convolution: SWConvLayerDesc, global: SWMatMulLayerDesc,
          geometries: [Int: GraphAttentionGeometry]?, sizes: [Int]) {
        let inputs = convolution.inChannels.intValue
        let outputs = convolution.outChannels.intValue
        let globals = global.inChannels.intValue
        let kernel = geometries == nil ? 3 : 1
        let taps = kernel * kernel
        let depth = (inputs * taps + 31) / 32 * 32
        guard inputs == 22, outputs >= depth, outputs.isMultiple(of: 32),
              globals == 19, global.outChannels.intValue == outputs,
              convolution.convXSize.intValue == kernel, convolution.convYSize.intValue == kernel,
              convolution.dilationX == 1, convolution.dilationY == 1 else { return nil }
        let weights = UnsafeBufferPointer(start: convolution.weights, count: inputs * outputs * taps).map(Float16.init)
        guard weights.allSatisfy({ $0.isFinite }) else { return nil }
        var packed = [Float16](repeating: 0, count: depth * outputs)
        for tap in 0..<taps {
            for plane in 0..<inputs {
                for channel in 0..<outputs {
                    packed[(tap * inputs + plane) * outputs + channel] = weights[(channel * inputs + plane) * taps + tap]
                }
            }
        }
        let width = sequence.width
        // Gather, attention and policy restoration all use the same geometry index.
        let positions: [UInt32]
        if let geometries {
            positions = sizes.flatMap { size -> [UInt32] in
                let map = BentYSequence.canvasPoints(geometries[size]!, size: size, width: width)
                return map.map(UInt32.init) + Array(repeating: UInt32.max, count: sequence.points.count - map.count)
            }
        } else {
            positions = sequence.points.map(UInt32.init)
        }
        let neighbors: [Int32] = geometries != nil ? [0] : sequence.points.flatMap { point in
            (0..<9).map { tap -> Int32 in
                let x = point % width + tap % 3 - 1
                let y = point / width + tap / 3 - 1
                return (0..<width).contains(x) && (0..<width).contains(y) ? Int32(y * width + x) : -1
            }
        }
        let globalWeights = Array(UnsafeBufferPointer(start: global.weights, count: globals * outputs))
        guard let stemWeights = PackedMetalTrunk.upload(device, packed),
              let globalBuffer = PackedMetalTrunk.upload(device, globalWeights),
              let stencil = PackedMetalTrunk.upload(device, neighbors),
              let playable = PackedMetalTrunk.upload(device, positions) else { return nil }

        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        let definitions = "#define STEM_DEPTH \(depth)\n"
        do {
            let library = try device.makeLibrary(source: definitions + PackedMetalShaders.stem, options: options)
            guard let global = library.makeFunction(name: "projectStemGlobal"),
                  let pack = library.makeFunction(name: "packStem"),
                  let stem = library.makeFunction(name: "stemProduct") else { return nil }
            globalPipeline = try device.makeComputePipelineState(function: global)
            packPipeline = try device.makeComputePipelineState(function: pack)
            stemPipeline = try device.makeComputePipelineState(function: stem)
            guard globalPipeline.maxTotalThreadsPerThreadgroup >= 64,
                  packPipeline.maxTotalThreadsPerThreadgroup >= 64,
                  stemPipeline.threadExecutionWidth == 32,
                  stemPipeline.maxTotalThreadsPerThreadgroup >= 32 else { return nil }
        } catch {
            printError("Metal backend: transformer kernels unavailable: \(error)")
            return nil
        }
        self.device = device
        parameters = Parameters(area: UInt32(width * width), points: UInt32(sequence.points.count),
            inputChannels: UInt32(inputs), outputChannels: UInt32(outputs), globalChannels: UInt32(globals))
        self.depth = depth
        self.stemWeights = stemWeights
        self.globalWeights = globalBuffer
        self.stencil = stencil
        self.playable = playable
    }

    func makeBuffers(batch: Int) -> Buffers? {
        guard let spatial = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.inputChannels * parameters.area) * 4, options: .storageModeShared),
              let global = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.globalChannels) * 4, options: .storageModeShared),
              let bias = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.outputChannels) * 4, options: .storageModePrivate)
        else { return nil }
        return Buffers(spatial: spatial, global: global, bias: bias)
    }

    func stage(_ buffers: Buffers, spatial: UnsafePointer<Float>, global: UnsafePointer<Float>, batch: Int) {
        buffers.spatial.contents().copyMemory(from: spatial,
            byteCount: batch * inputStride * MemoryLayout<Float>.stride)
        buffers.global.contents().copyMemory(from: global,
            byteCount: batch * Int(parameters.globalChannels) * MemoryLayout<Float>.stride)
    }

    func encode(
        to encoder: MTLComputeCommandEncoder, buffers: Buffers, geometry: MTLBuffer,
        output: MTLBuffer, mask: MTLBuffer, patches: MTLBuffer, batch: Int
    ) {
        let vectors = Int(parameters.outputChannels / 4)
        func bind(_ pipeline: MTLComputePipelineState, _ buffers: [MTLBuffer]) {
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
            var parameters = self.parameters
            encoder.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: buffers.count)
        }
        let group = MTLSize(width: 64, height: 1, depth: 1)
        let points = Int(parameters.points)
        bind(globalPipeline, [buffers.global, globalWeights, buffers.bias])
        encoder.dispatchThreads(MTLSize(width: vectors, height: batch, depth: 1), threadsPerThreadgroup: group)
        bind(packPipeline, [buffers.spatial, stencil, playable, mask, patches, geometry])
        encoder.dispatchThreads(MTLSize(width: depth * points, height: batch, depth: 1), threadsPerThreadgroup: group)
        bind(stemPipeline, [patches, stemWeights, buffers.bias, output])
        var rows = UInt32(batch * points)
        encoder.setBytes(&rows, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: Int(parameters.outputChannels) / 32,
                                             height: (Int(rows) + 31) / 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
