import Foundation
import Metal

// Nested convolutional residual blocks with optional global pooling.
final class MetalCNN: DirectMetalModel {
    private struct Pool {
        let norm: MTLBuffer
        let projection: MTLBuffer
    }

    private struct Layer {
        let pre: MTLBuffer
        let regular: MTLBuffer
        let pool: Pool?
        let mid: MTLBuffer
        let final: MTLBuffer
    }

    private struct Block {
        let pre: MTLBuffer
        let down: MTLBuffer
        let layers: [Layer]
        let post: MTLBuffer
        let up: MTLBuffer
    }

    private struct Workspace {
        let capacity: Int
        let spatial: MTLBuffer
        let global: MTLBuffer
        let outputs: MTLBuffer
        let trunk: MTLBuffer
        let mask: MTLBuffer
        let inner: MTLBuffer
        let normalized: MTLBuffer
        let coefficients: MTLBuffer
        let result: MTLBuffer
        let pooled: MTLBuffer
        let bias: MTLBuffer
    }

    private let device: MTLDevice
    private let pipelines: [String: MTLComputePipelineState]
    private let width: Int
    private let outer: Int
    private let inner: Int
    private let pool: Int
    private let stem: MTLBuffer
    private let global: MTLBuffer
    private let tip: MTLBuffer
    private let products: MTLBuffer
    private let readout: MTLBuffer
    private let headCount: Int
    private let headColumns: Int
    private let blocks: [Block]
    private var workspace: Workspace?
    private let tileRows = 64
    private let tileCols = 32
    private let tileGroups = 2

    @available(macOS 26.0, *)
    init?(device: MTLDevice, model: SWModelDesc, width: Int) {
        let descriptor = model.trunk
        let outer = descriptor.initialConv.outChannels.intValue
        let inner = descriptor.midNumChannels.intValue
        let pool = descriptor.gpoolNumChannels.intValue
        let regular = inner - pool
        guard device.supportsFamily(.metal4), outer > inner, inner > pool, pool > 0,
              [outer, inner, pool].allSatisfy({$0.isMultiple(of: 32)}),
              let first = descriptor.blockDescriptors.first as? SWNestedBottleneckResidualBlockDesc,
              first.preActivation == .relu || first.preActivation == .mish else { return nil }
        let kind = first.preActivation
        func upload<T>(_ values: [T]) -> MTLBuffer? {
            values.withUnsafeBufferPointer { ptr in
                guard let start = ptr.baseAddress else { return nil }
                return device.makeBuffer(bytes: start, length: ptr.count * MemoryLayout<T>.stride, options: .storageModeShared)
            }
        }
        func norm(_ bn: SWBatchNormLayerDesc, _ activation: ActivationKind, _ count: Int) -> MTLBuffer? {
            guard bn.numChannels.intValue == count, activation == kind else { return nil }
            let values = Array(UnsafeBufferPointer(start: bn.mergedScale, count: count)) +
                         Array(UnsafeBufferPointer(start: bn.mergedBias, count: count))
            return upload(values)
        }
        func filters(_ descriptors: [SWConvLayerDesc], _ size: Int, _ inputs: Int, _ outputs: Int, padded: Int? = nil) -> MTLBuffer? {
            let count = padded ?? inputs
            let taps = size * size
            // Only bottleneck 3×3 filters use the strip transform. The padded
            // stem and pointwise projections stay in spatial order.
            let transform = size == 3 && padded == nil
            let depth = transform ? 18 : taps
            var data = [Float16](repeating: 0, count: depth * count * outputs)
            var offset = 0
            for d in descriptors {
                let channels = d.outChannels.intValue
                guard d.convXSize.intValue == size && d.convYSize.intValue == size,
                      d.dilationX == 1, d.dilationY == 1, d.inChannels.intValue == inputs,
                      offset + channels <= outputs else { return nil }
                let w = d.weights
                // Pooling filters follow the regular output channels.
                for tap in 0..<(transform ? 3 : taps) {
                    for i in 0..<inputs {
                        let base = (tap * count + i) * outputs + offset
                        for o in 0..<channels {
                            let j = (o * inputs + i) * taps + tap
                            let k = base + o
                            data[k] = Float16(w[j])
                            if transform {
                                // Gg at 0, ±1/√2, ±√2 and infinity. Adjacent
                                // horizontal taps share one matrix per coefficient.
                                let pitch = 3 * inputs * outputs
                                let lo = w[j] + 0.5 * w[j + 6]
                                let hi = w[j] + 2 * w[j + 6]
                                let mid = Float(0.7071067811865476) * w[j + 3]
                                data[k + pitch] = Float16((-2.0 / 3.0) * (lo + mid))
                                data[k + 2 * pitch] = Float16((-2.0 / 3.0) * (lo - mid))
                                data[k + 3 * pitch] = Float16((hi + 2 * mid) / 6)
                                data[k + 4 * pitch] = Float16((hi - 2 * mid) / 6)
                                data[k + 5 * pitch] = Float16(w[j + 6])
                            }
                        }
                    }
                }
                offset += channels
            }
            return offset == outputs ? upload(data) : nil
        }
        let p = model.policyHead
        let v = model.valueHead
        let policy = p.p1Conv.outChannels.intValue
        let value = v.v1Conv.outChannels.intValue
        let hidden = v.v2Mul.outChannels.intValue
        let headColumns = 2 * policy + value
        guard (descriptor.sgfMetadataEncoder?.numInputMetaChannels ?? 0) == 0,
              model.numInputChannels.intValue == 22,
              descriptor.initialMatMul.inChannels.intValue == 19,
              descriptor.initialMatMul.outChannels.intValue == outer,
              descriptor.trunkNormKind != TRUNK_NORM_KIND_RMSNORM,
              let tip = norm(descriptor.trunkTipBN, descriptor.trunkTipActivation, outer),
              let stem = filters([descriptor.initialConv], 3, 22, outer, padded: 32),
              let global = device.makeBuffer(bytes: descriptor.initialMatMul.weights, length: 19 * outer * 4,
                                             options: .storageModeShared),
              policy > 0, value > 0, hidden > 0, hidden * 4 <= device.maxThreadgroupMemoryLength,
              p.g1Conv.outChannels.intValue == policy,
              headColumns <= inner, headColumns.isMultiple(of: 32),
              p.g1Activation == kind, p.p1Activation == kind, v.v1Activation == kind, v.v2Activation == kind,
              p.p2Conv.isPointwise, p.p2Conv.outChannels.intValue == 1,
              p.gpoolToPassMul.outChannels.intValue == 1, p.gpoolToPassBias == nil,
              v.v3Mul.outChannels.intValue == 3, v.sv3Mul.outChannels.intValue == 6,
              let products = filters([p.p1Conv, p.g1Conv, v.v1Conv], 1, outer, headColumns)
        else { return nil }
        // The scalar readout is a flat array matching Head in metal-cnn.metal.
        var values: [Float] = []
        func append(_ p: UnsafeMutablePointer<Float>, _ count: Int) {
            values.append(contentsOf: UnsafeBufferPointer(start: p, count: count))
        }
        for n in [p.p1BN, p.g1BN, v.v1BN] {
            append(n.mergedScale, n.numChannels.intValue)
            append(n.mergedBias, n.numChannels.intValue)
        }
        for i in 0..<policy { values.append(Float(Float16(p.p2Conv.weights[i]))) }
        append(p.gpoolToBiasMul.weights, 3 * policy * policy)
        append(p.gpoolToPassMul.weights, 3 * policy)
        append(v.v2Mul.weights, 3 * value * hidden)
        append(v.v2Bias.weights, hidden)
        append(v.v3Mul.weights, hidden * 3)
        append(v.sv3Mul.weights, hidden * 6)
        append(v.v3Bias.weights, 3)
        append(v.sv3Bias.weights, 6)
        guard let readout = upload(values) else { return nil }
        self.stem = stem
        self.global = global
        self.tip = tip
        self.products = products
        self.readout = readout
        self.headCount = policy + value
        self.headColumns = headColumns

        var blocks: [Block] = []
        for desc in descriptor.blockDescriptors {
            guard let b = desc as? SWNestedBottleneckResidualBlockDesc,
                  let pre = norm(b.preBN, b.preActivation, outer),
                  let down = filters([b.preConv], 1, outer, inner),
                  let post = norm(b.postBN, b.postActivation, inner),
                  let up = filters([b.postConv], 1, inner, outer) else { return nil }
            var layers: [Layer] = []
            for sub in b.blockDescriptors {
                if let d = sub as? SWResidualBlockDesc {
                    guard let p = norm(d.preBN, d.preActivation, inner),
                          let r = filters([d.regularConv], 3, inner, inner),
                          let m = norm(d.midBN, d.midActivation, inner),
                          let f = filters([d.finalConv], 3, inner, inner) else { return nil }
                    layers.append(Layer(pre: p, regular: r, pool: nil, mid: m, final: f))
                } else if let d = sub as? SWGlobalPoolingResidualBlockDesc {
                    guard let p = norm(d.preBN, d.preActivation, inner),
                          d.regularConv.outChannels.intValue == regular,
                          let r = filters([d.regularConv, d.gpoolConv], 3, inner, inner),
                          let g = norm(d.gpoolBN, d.gpoolActivation, pool),
                          d.gpoolToBiasMul.inChannels.intValue == 3 * pool,
                          d.gpoolToBiasMul.outChannels.intValue == regular,
                          let w = device.makeBuffer(bytes: d.gpoolToBiasMul.weights, length: 3 * pool * regular * 4,
                                                    options: .storageModeShared),
                          let m = norm(d.midBN, d.midActivation, regular),
                          let f = filters([d.finalConv], 3, regular, inner) else { return nil }
                    layers.append(Layer(pre: p, regular: r, pool: Pool(norm: g, projection: w), mid: m, final: f))
                } else { return nil }
            }
            blocks.append(Block(pre: pre, down: down, layers: layers, post: post, up: up))
        }

        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        let definitions = """
        #define OUTER \(outer)
        #define INNER \(inner)
        #define POLICY \(policy)
        #define VALUE \(value)
        #define HIDDEN \(hidden)
        #define GPOOL \(pool)
        #define MISH \(kind == .mish ? 1 : 0)
        #define TM \(tileRows)
        #define TN \(tileCols)
        #define TG \(tileGroups)

        """
        var pipeline: [String: MTLComputePipelineState] = [:]
        do {
            let library = try device.makeLibrary(source: definitions + PackedMetalShaders.cnn, options: options)
            for name in library.functionNames {
                guard let f = library.makeFunction(name: name) else { return nil }
                let p = try device.makeComputePipelineState(function: f)
                guard p.threadExecutionWidth == 32, p.maxTotalThreadsPerThreadgroup >= 192 else { return nil }
                pipeline[name] = p
            }
        } catch {
            printError("Metal backend: CNN kernels unavailable: \(error)")
            return nil
        }
        self.device = device
        self.pipelines = pipeline
        self.width = width
        self.outer = outer
        self.inner = inner
        self.pool = pool
        self.blocks = blocks
    }

    private func prepare(batch: Int) -> Workspace? {
        if let workspace, workspace.capacity >= batch { return workspace }
        workspace = nil
        // The stem needs a halo. Each transformed plane needs a sentinel
        // at each end to cover its leftmost and rightmost neighbors.
        let rows = batch * (width + 1) * (width + 1)
        let extended = rows + 2 * (width + 2)
        let strips = batch * ((width + 3) / 4) * (width + 1)
        let normalizedCount = max(rows * outer, extended * 32, (strips + 2) * 6 * inner)
        guard normalizedCount <= Int(Int32.max) else { return nil }
        func allocate(_ bytes: Int, _ shared: Bool = false) -> MTLBuffer? {
            guard bytes <= device.maxBufferLength else { return nil }
            return device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)
        }
        guard let spatial = allocate(batch * width * width * 22 * 4, true),
              let global = allocate(batch * 19 * 4, true),
              let outputs = allocate(batch * (width * width + 6) * 4, true),
              let trunk = allocate(rows * outer * 4),
              let mask = allocate(rows * 4),
              let innerBuffer = allocate(rows * inner * 4),
              let normalized = allocate(normalizedCount * 2),
              let coefficients = allocate(strips * 6 * inner * 2),
              let result = allocate(rows * inner * 4),
              let pooled = allocate(batch * 3 * max(pool, headCount) * 4),
              let bias = allocate(batch * outer * 4)
        else { return nil }
        workspace = Workspace(capacity: batch, spatial: spatial, global: global, outputs: outputs,
            trunk: trunk, mask: mask, inner: innerBuffer, normalized: normalized,
            coefficients: coefficients, result: result, pooled: pooled, bias: bias)
        return workspace
    }

    func encode(_ encoder: MTLComputeCommandEncoder, batch: Int,
                spatial: UnsafePointer<Float>, global: UnsafePointer<Float>) -> MTLBuffer? {
        guard let b = prepare(batch: batch) else { return nil }
        b.spatial.contents().copyMemory(from: spatial, byteCount: batch * width * width * 22 * 4)
        b.global.contents().copyMemory(from: global, byteCount: batch * 19 * 4)
        let stride = width + 1
        let rows = batch * stride * stride
        // Kernel views shrink with the current batch. Buffers keep their largest capacity.
        let stripRows = (width + 3) / 4
        let strips = batch * stripRows * stride
        var geometry = SIMD8(UInt32(width), UInt32(stride), UInt32(stride * stride), UInt32(rows),
                             UInt32(strips), UInt32(stripRows), UInt32(stripRows * stride), UInt32(strips + 2))
        func bind(_ name: String, _ buffers: [MTLBuffer]) {
            encoder.setComputePipelineState(pipelines[name]!)
            for (i, buf) in buffers.enumerated() {
                encoder.setBuffer(buf, offset: 0, index: i)
            }
            encoder.setBytes(&geometry, length: 32, index: buffers.count)
        }
        func threads(_ count: Int) {
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        func groups(_ x: Int, _ y: Int, _ threads: Int) {
            encoder.dispatchThreadgroups(MTLSize(width: x, height: y, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
        func affine(_ input: MTLBuffer, _ norm: MTLBuffer, _ channels: Int) {
            bind("cnnAffine", [input, norm, b.mask, b.normalized])
            var n = UInt32(channels)
            encoder.setBytes(&n, length: 4, index: 5)
            threads(rows * channels / 4)
        }
        func convolve(_ input: MTLBuffer, _ norm: MTLBuffer, _ weights: MTLBuffer,
                     _ output: MTLBuffer, reduced: Bool, residual: Bool) {
            let channels = reduced ? inner - pool : inner
            bind(reduced ? "cnnTransformReduced" : "cnnTransformFull", [input, norm, b.mask, b.bias, b.normalized])
            threads((strips + 2) * channels / 4)
            bind(reduced ? "cnnProductsReduced" : "cnnProductsFull", [b.normalized, weights, b.coefficients])
            let grid = MTLSize(width: (inner + tileCols - 1) / tileCols,
                               height: (strips + tileRows - 1) / tileRows, depth: 6)
            encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: tileGroups * 32, height: 1, depth: 1))
            bind("cnnRecover", [b.coefficients, output])
            var add = UInt32(residual ? 1 : 0)
            encoder.setBytes(&add, length: 4, index: 3)
            threads(strips * inner / 4)
        }
        func project(_ name: String, _ weights: MTLBuffer, _ output: MTLBuffer, _ channels: Int) {
            bind(name, [b.normalized, weights, output])
            groups((channels + tileCols - 1) / tileCols, (rows + tileRows - 1) / tileRows, tileGroups * 32)
        }
        bind("cnnInput", [b.spatial, b.normalized, b.mask])
        threads((rows + 2 * (stride + 1)) * 32)
        bind("cnnGlobal", [b.global, self.global, b.bias])
        threads(batch * outer / 4)
        project("cnnStem", stem, b.trunk, outer)
        bind("cnnStemBias", [b.trunk, b.bias])
        threads(rows * outer / 4)
        for block in blocks {
            affine(b.trunk, block.pre, outer)
            project("cnnPre", block.down, b.inner, inner)
            for layer in block.layers {
                convolve(b.inner, layer.pre, layer.regular, b.result, reduced: false, residual: false)
                if let g = layer.pool {
                    bind("cnnPool", [b.result, g.norm, b.mask, b.pooled])
                    groups(pool, batch, 32)
                    bind("cnnBias", [b.pooled, g.projection, b.bias])
                    threads(batch * (inner - pool) / 4)
                }
                convolve(b.result, layer.mid, layer.final, b.inner, reduced: layer.pool != nil, residual: true)
            }
            affine(b.inner, block.post, inner)
            project("cnnPost", block.up, b.trunk, outer)
        }
        // Reuse the inner residual buffer for all three head projections.
        affine(b.trunk, tip, outer)
        project("cnnHead", products, b.inner, headColumns)
        bind("cnnHeadPool", [b.inner, readout, b.mask, b.pooled])
        groups(headCount, batch, 32)
        bind("cnnReadout", [b.pooled, readout, b.bias, b.outputs])
        groups(batch, 1, 192)
        bind("cnnPolicy", [b.inner, readout, b.bias, b.mask, b.outputs])
        groups(batch * width * width, 1, 32)
        return b.outputs
    }
}
