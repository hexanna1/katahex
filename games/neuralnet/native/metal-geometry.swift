import MetalPerformanceShadersGraph

extension SWConvLayerDesc {
    var isPointwise: Bool { convXSize.intValue == 1 && convYSize.intValue == 1 }
}

struct GraphAttentionGeometry {
    let points: [Int]
    let bias: [Float32]
}

public func addSWTransformerGraphGeometry(
    descriptor: SWTransformerAttentionBlockDesc,
    width: Int32,
    numPoints: Int32,
    points: UnsafeMutablePointer<Int32>,
    bias: UnsafeMutablePointer<Float32>
) {
    let count = Int(numPoints)
    let geometry = GraphAttentionGeometry(
        points: Array(UnsafeBufferPointer(start: points, count: count)).map { Int($0) },
        bias: Array(UnsafeBufferPointer(start: bias, count: descriptor.numHeads * count * count)))
    if descriptor.graphGeometry == nil { descriptor.graphGeometry = [:] }
    descriptor.graphGeometry![Int(width)] = geometry
}

// Packed tokens retain their square-board indices for RoPE.
struct IndexedBoardSequence: PackedBoardSequence {
    let width: Int
    let points: [Int]

    static func triangle(width: Int) -> IndexedBoardSequence {
        let points = (0..<width).flatMap { y in (0..<(width - y)).map { x in y * width + x } }
        return IndexedBoardSequence(width: width, points: points)
    }

    static func yavalath(width: Int) -> IndexedBoardSequence {
        // Smaller boards sit at the upper left. Keep their union and apply each row's mask.
        let points = (0..<(width * width)).filter { point in
            let x = point % width
            let y = point / width
            return stride(from: 1, through: width, by: 2).contains { size in
                let radius = (size - 1) / 2
                return x < size && y < size && x + y >= radius && x + y <= 3 * radius
            }
        }
        return IndexedBoardSequence(width: width, points: points)
    }

    func indices(_ graph: MPSGraph, _ values: [Int]) -> MPSGraphTensor {
        let codes = values.map { Int32($0) }
        let data = codes.withUnsafeBufferPointer { Data(buffer: $0) }
        return graph.constant(data, shape: [codes.count as NSNumber], dataType: .int32)
    }

    func gather(_ graph: MPSGraph, _ source: MPSGraphTensor) -> MPSGraphTensor {
        let channels = source.shape![1]
        let flat = graph.reshape(source, shape: [-1, channels, (width * width) as NSNumber], name: nil)
        let packed = graph.gather(withUpdatesTensor: flat, indicesTensor: indices(graph, points), axis: 2, batchDimensions: 0, name: nil)
        return graph.reshape(packed, shape: [-1, channels, 1, points.count as NSNumber], name: nil)
    }

    func restore(_ graph: MPSGraph, _ source: MPSGraphTensor) -> MPSGraphTensor {
        let channels = source.shape![1]
        let flat = graph.reshape(source, shape: [-1, channels, points.count as NSNumber], name: nil)
        let first = graph.sliceTensor(flat, dimension: 2, start: 0, length: 1, name: nil)
        let zero = graph.multiplication(first, graph.constant(0.0, dataType: source.dataType), name: nil)
        let padded = graph.concatTensors([flat, zero], dimension: 2, name: nil)
        var reverse = [Int](repeating: points.count, count: width * width)
        for (index, point) in points.enumerated() { reverse[point] = index }
        let restored = graph.gather(withUpdatesTensor: padded, indicesTensor: indices(graph, reverse), axis: 2, batchDimensions: 0, name: nil)
        return graph.reshape(restored, shape: [-1, channels, width as NSNumber, width as NSNumber], name: nil)
    }
}

extension BlockStack {
    static func graphGeometry(_ block: BlockDescriptor) -> [Int: GraphAttentionGeometry]? {
        if let attention = block as? SWTransformerAttentionBlockDesc { return attention.graphGeometry }
        if let nested = block as? SWNestedBottleneckResidualBlockDesc {
            return nested.blockDescriptors.compactMap(graphGeometry).first
        }
        return nil
    }

    static func boardSequence(
        _ graph: MPSGraph, mask: MPSGraphTensor, blocks: [BlockDescriptor],
        width: Int, height: Int, packY: Bool, packYavalath: Bool
    ) -> (any PackedBoardSequence)? {
        guard width == height, !blocks.isEmpty, blocks.allSatisfy(TokenLayout.supports) else { return nil }
        if let geometries = blocks.compactMap(graphGeometry).first {
            return BentYSequence.make(graph: graph, width: width, geometries: geometries, mask: mask)
        }
        if packY { return IndexedBoardSequence.triangle(width: width) }
        if packYavalath { return IndexedBoardSequence.yavalath(width: width) }
        return nil
    }
}
