// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "Endymion",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(
            name: "EndymionMemory",
            targets: ["EndymionMemory"]
        ),
        .library(
            name: "EndymionPedagogy",
            targets: ["EndymionPedagogy"]
        ),
        .library(
            name: "EndymionInference",
            targets: ["EndymionInference"]
        ),
        .library(
            name: "EndymionTools",
            targets: ["EndymionTools"]
        ),
        .library(
            name: "EndymionRAG",
            targets: ["EndymionRAG"]
        ),
        .library(
            name: "EndymionCore",
            targets: ["EndymionCore"]
        ),
        .library(
            name: "EndymionEval",
            targets: ["EndymionEval"]
        ),
        .library(
            name: "EndymionServer",
            targets: ["EndymionServer"]
        ),
        .library(
            name: "EndymionUI",
            targets: ["EndymionUI"]
        ),
        .executable(
            name: "endymion-cli",
            targets: ["EndymionCLI"]
        ),
        .executable(
            name: "endymion-eval",
            targets: ["EndymionEvalCLI"]
        ),
        .executable(
            name: "endymion-server",
            targets: ["EndymionServerCLI"]
        ),
        .executable(
            name: "EndymionApp",
            targets: ["EndymionApp"]
        )
    ],
    dependencies: [
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
            .upToNextMinor(from: "0.33.0")
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift-lm.git",
            .upToNextMinor(from: "3.33.0")
        ),
        .package(
            url: "https://github.com/huggingface/swift-huggingface.git",
            from: "0.9.0"
        ),
        .package(
            url: "https://github.com/huggingface/swift-transformers.git",
            from: "1.3.0"
        ),
        .package(
            url: "https://github.com/groue/GRDB.swift.git",
            from: "7.0.0"
        )
    ],
    targets: [
        .target(
            name: "EndymionMemory",
            dependencies: [
                .product(name: "GRDB", package: "GRDB.swift")
            ]
        ),
        .target(
            name: "EndymionPedagogy",
            dependencies: []
        ),
        .target(
            name: "EndymionInference",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "EndymionTools",
            dependencies: []
        ),
        .target(
            name: "EndymionRAG",
            dependencies: [
                "EndymionMemory",
                "EndymionTools",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "EndymionCore",
            dependencies: [
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionTools",
                "EndymionRAG",
                "EndymionInference"
            ]
        ),
        .executableTarget(
            name: "EndymionCLI",
            dependencies: [
                "EndymionCore",
                "EndymionInference",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools"
            ]
        ),
        .target(
            name: "EndymionEval",
            dependencies: [
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .executableTarget(
            name: "EndymionEvalCLI",
            dependencies: [
                "EndymionEval",
                "EndymionCore",
                "EndymionInference",
                "EndymionMemory",
                "EndymionRAG",
                "EndymionTools"
            ]
        ),
        .target(
            name: "EndymionServer",
            dependencies: [
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .executableTarget(
            name: "EndymionServerCLI",
            dependencies: [
                "EndymionServer",
                "EndymionCore",
                "EndymionMemory",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .target(
            name: "EndymionUI",
            dependencies: [
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .executableTarget(
            name: "EndymionApp",
            dependencies: [
                "EndymionUI",
                "EndymionCore",
                "EndymionMemory",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .testTarget(
            name: "EndymionMemoryTests",
            dependencies: [
                "EndymionMemory"
            ]
        ),
        .testTarget(
            name: "EndymionPedagogyTests",
            dependencies: [
                "EndymionPedagogy"
            ]
        ),
        .testTarget(
            name: "EndymionInferenceTests",
            dependencies: [
                "EndymionInference"
            ]
        ),
        .testTarget(
            name: "EndymionToolsTests",
            dependencies: [
                "EndymionTools"
            ]
        ),
        .testTarget(
            name: "EndymionRAGTests",
            dependencies: [
                "EndymionRAG",
                "EndymionMemory",
                "EndymionTools"
            ]
        ),
        .testTarget(
            name: "EndymionCoreTests",
            dependencies: [
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .testTarget(
            name: "EndymionEvalTests",
            dependencies: [
                "EndymionEval",
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .testTarget(
            name: "EndymionServerTests",
            dependencies: [
                "EndymionServer",
                "EndymionCore",
                "EndymionMemory",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        ),
        .testTarget(
            name: "EndymionUITests",
            dependencies: [
                "EndymionUI",
                "EndymionCore",
                "EndymionMemory",
                "EndymionPedagogy",
                "EndymionRAG",
                "EndymionTools",
                "EndymionInference"
            ]
        )
    ]
)
