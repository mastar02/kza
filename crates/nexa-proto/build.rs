use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto_root = PathBuf::from("proto");
    let protos = [
        proto_root.join("nexa/v1/common.proto"),
        proto_root.join("nexa/v1/audio.proto"),
        proto_root.join("nexa/v1/ml.proto"),
        proto_root.join("nexa/v1/memory.proto"),
        proto_root.join("nexa/v1/control.proto"),
        #[cfg(feature = "private-pair")]
        proto_root.join("nexa/v1/review_ingress.proto"),
    ];

    for proto in &protos {
        println!("cargo:rerun-if-changed={}", proto.display());
    }

    let builder = tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .skip_debug(".nexa.v1.TranscribeRequest")
        .skip_debug(".nexa.v1.TranscribeResponse")
        .skip_debug(".nexa.v1.WakeReplay")
        .skip_debug(".nexa.v1.WakeRates")
        .skip_debug(".nexa.v1.TrialVoice")
        .skip_debug(".nexa.v1.LiteralProbe")
        .skip_debug(".nexa.v1.SpanishPair")
        .skip_debug(".nexa.v1.SpanishMarks");
    // prost requires Debug on Message. Supply redacted implementations for
    // the dedicated review exchange, including the two oneof bodies.
    #[cfg(feature = "private-pair")]
    let builder = [
        ".nexa.v1.ReviewFrame",
        ".nexa.v1.ReviewDirective",
        ".nexa.v1.ReviewHello",
        ".nexa.v1.ReviewGrant",
        ".nexa.v1.ReviewFetch",
        ".nexa.v1.ReviewSealed",
        ".nexa.v1.ReviewIncomplete",
    ]
    .into_iter()
    .fold(builder, |builder, path| builder.skip_debug(path));

    builder.compile_protos(&protos, &[proto_root])?;

    Ok(())
}
