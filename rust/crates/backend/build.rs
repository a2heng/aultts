fn main() {
    println!("cargo:rerun-if-changed=src/arm_neon.c");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("arm") {
        cc::Build::new()
            .file("src/arm_neon.c")
            .flag("-O3")
            .compile("tts_arm_neon");
    }
}
